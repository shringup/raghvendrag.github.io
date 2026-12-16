#!/usr/bin/env python3
"""Reduced electrochemical/thermal/ageing model for a Samsung INR18650-29E.

This is an engineering demonstration, not a validated production P2D model.
The manufacturer data file contains capacity benchmarks, not transient voltage
or temperature traces. Validation therefore compares discharge capacity only.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

R_GAS = 8.314462618
T_REF_K = 296.15  # manufacturer room-temperature reference: 23 C


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class Cell:
    capacity_ah: float = 2.75  # Samsung's standard capacity reference
    cutoff_v: float = 2.50
    radius_m: float = 9.2e-3
    height_m: float = 65e-3
    mass_kg: float = 0.048
    heat_capacity_j_kgk: float = 1000.0
    density_kg_m3: float = 2300.0
    cp_j_kgk: float = 1000.0
    radial_k_w_mk: float = 0.35
    axial_k_w_mk: float = 22.0
    r0_ohm: float = 0.030
    rpol_ohm: float = 0.012
    ea_resistance_j_mol: float = 18000.0
    entropic_v_k: float = 1.5e-4


@dataclass(frozen=True)
class Grid:
    nr: int = 3
    nz: int = 6
    dt_s: float = 2.0


@dataclass
class AgeingState:
    """Illustrative stress-driven ageing state; coefficients are unvalidated."""
    capacity_loss_ah: float = 0.0
    gas_mol: float = 0.0


@dataclass(frozen=True)
class AgeingParams:
    sei_rate_ah_per_s: float = 2e-11
    sei_activation_j_mol: float = 35000.0
    gas_rate_mol_per_s_v: float = 3e-9
    gas_overpotential_threshold_v: float = 0.08
    headspace_m3: float = 2e-7


class AgeingModel:
    """Toy SEI/gas bookkeeping for scenario exploration, not validated life prediction."""
    def __init__(self, cell: Cell = Cell(), params: AgeingParams = AgeingParams()):
        self.cell, self.params = cell, params
        self.state = AgeingState()

    def step(self, current_a: float, overpotential_v: float, temp_k: float, dt_s: float) -> dict[str, float]:
        p = self.params
        arrhenius = math.exp(clamp(-p.sei_activation_j_mol / R_GAS * (1 / temp_k - 1 / T_REF_K), -30, 30))
        self.state.capacity_loss_ah += p.sei_rate_ah_per_s * arrhenius * abs(current_a) * dt_s
        excess = max(0.0, abs(overpotential_v) - p.gas_overpotential_threshold_v)
        self.state.gas_mol += p.gas_rate_mol_per_s_v * excess * math.exp(clamp((temp_k - T_REF_K) / 18, -6, 6)) * dt_s
        pressure_pa = self.state.gas_mol * R_GAS * temp_k / p.headspace_m3
        return {"capacity_ah": max(0.0, self.cell.capacity_ah - self.state.capacity_loss_ah),
                "gas_mol": self.state.gas_mol, "pressure_kpa": pressure_pa / 1000}


def ocv(soc: float) -> float:
    """Smooth, illustrative OCV map; not digitized cell-specific OCV data."""
    z = clamp(soc, 0.001, 0.999)
    return 3.48 + 0.48 * z + 0.10 * math.tanh((z - 0.12) / 0.055) + 0.11 * math.tanh((z - 0.83) / 0.07)


class Thermal3D:
    """Axisymmetric r-z finite-volume thermal grid (theta symmetry)."""
    def __init__(self, cell: Cell, grid: Grid, ambient_c: float, h_w_m2k: float):
        self.cell, self.grid = cell, grid
        self.ambient_k, self.h = ambient_c + 273.15, h_w_m2k
        dr, dz = cell.radius_m / grid.nr, cell.height_m / grid.nz
        self.dr, self.dz = dr, dz
        self.temp = [[self.ambient_k for _ in range(grid.nz)] for _ in range(grid.nr)]
        self.vol = [[math.pi * (((i + 1) * dr) ** 2 - (i * dr) ** 2) * dz for _ in range(grid.nz)] for i in range(grid.nr)]

    def mean_k(self) -> float:
        weights = [self.vol[i][k] for i in range(len(self.temp)) for k in range(len(self.temp[0]))]
        vals = [self.temp[i][k] for i in range(len(self.temp)) for k in range(len(self.temp[0]))]
        return sum(t * v for t, v in zip(vals, weights)) / sum(weights)

    def max_k(self) -> float:
        return max(map(max, self.temp))

    def step(self, heat_w: float, dt: float) -> None:
        c, g = self.cell, self.grid
        new = [row[:] for row in self.temp]
        total_vol = math.pi * c.radius_m**2 * c.height_m
        for i in range(g.nr):
            r0, r1, rc = i * self.dr, (i + 1) * self.dr, (i + 0.5) * self.dr
            for k in range(g.nz):
                t = self.temp[i][k]
                q = heat_w * self.vol[i][k] / total_vol
                # Radial conduction through cylindrical faces.
                for j in (i - 1, i + 1):
                    if 0 <= j < g.nr:
                        rf = r0 if j < i else r1
                        area = 2 * math.pi * rf * self.dz
                        dist = self.dr
                        conductance = c.radial_k_w_mk * area / dist
                        q += conductance * (self.temp[j][k] - t)
                # Axial conduction and end-cap convection.
                for j in (k - 1, k + 1):
                    area = math.pi * (r1 * r1 - r0 * r0)
                    if 0 <= j < g.nz:
                        q += c.axial_k_w_mk * area / self.dz * (self.temp[i][j] - t)
                    else:
                        q += self.h * area * (self.ambient_k - t)
                # Exposed curved surface: convection only on outer radial shell.
                if i == g.nr - 1:
                    area = 2 * math.pi * c.radius_m * self.dz
                    q += self.h * area * (self.ambient_k - t)
                mass = c.density_kg_m3 * self.vol[i][k]
                new[i][k] = t + q * dt / (mass * c.cp_j_kgk)
        self.temp = new


class BatteryModel:
    def __init__(self, cell: Cell = Cell(), grid: Grid = Grid()):
        self.cell, self.grid = cell, grid
        self.age = AgeingModel(cell)

    def simulate_discharge(self, c_rate: float, ambient_c: float = 23.0, h_w_m2k: float = 10.0) -> list[dict[str, float]]:
        if c_rate <= 0 or self.grid.dt_s <= 0:
            raise ValueError("c_rate and dt_s must be positive")
        current = c_rate * self.cell.capacity_ah
        thermal = Thermal3D(self.cell, self.grid, ambient_c, h_w_m2k)
        soc, t, rows = 0.999, 0.0, []
        usable_capacity = max(0.5, self.cell.capacity_ah - self.age.state.capacity_loss_ah)
        max_steps = math.ceil(1.2 * 3600 / (c_rate * self.grid.dt_s))
        for _ in range(max_steps):
            temp = thermal.mean_k()
            resistance_scale = math.exp(clamp(self.cell.ea_resistance_j_mol / R_GAS * (1 / temp - 1 / T_REF_K), -2, 2))
            fade_fraction = self.age.state.capacity_loss_ah / self.cell.capacity_ah
            r0 = self.cell.r0_ohm * resistance_scale * (1 + 1.8 * fade_fraction)
            rp = self.cell.rpol_ohm * resistance_scale * (1 + 2.1 * fade_fraction)
            voltage = ocv(soc) - current * (r0 + rp * (0.25 + 0.75 * (1 - soc)))
            if voltage <= self.cell.cutoff_v:
                break
            q_ohmic = current * current * r0
            q_polar = current * current * rp * (0.25 + 0.75 * (1 - soc))
            q_reversible = current * temp * self.cell.entropic_v_k
            heat = max(0.0, q_ohmic + q_polar + q_reversible)
            ageing = self.age.step(current, current * (r0 + rp), temp, self.grid.dt_s)
            thermal.step(heat, self.grid.dt_s)
            soc = max(0.0, soc - current * self.grid.dt_s / (3600 * usable_capacity))
            t += self.grid.dt_s
            rows.append({"time_s": t, "soc": soc, "current_a": current, "voltage_v": voltage,
                         "capacity_ah": current * t / 3600, "capacity_remaining_ah": ageing["capacity_ah"],
                         "gas_mol": ageing["gas_mol"], "pressure_kpa": ageing["pressure_kpa"],
                         "t_mean_c": thermal.mean_k() - 273.15,
                         "t_max_c": thermal.max_k() - 273.15, "heat_w": heat, "r_ohm": r0})
            if soc <= 0.0:
                break
        return rows


def read_benchmarks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate_capacity(model: BatteryModel, rows: Iterable[dict[str, str]]) -> tuple[list[dict[str, float | str]], dict[str, float]]:
    results = []
    for row in rows:
        rate = float(row["c_rate"])
        temp = float(row["ambient_c"])
        sim = model.simulate_discharge(rate, temp)
        predicted = sim[-1]["capacity_ah"] if sim else 0.0
        measured = float(row["capacity_ah"])
        results.append({"benchmark": row["benchmark"], "c_rate": rate, "ambient_c": temp,
                        "measured_ah": measured, "predicted_ah": predicted,
                        "error_ah": predicted - measured,
                        "error_pct_of_measured": 100 * (predicted - measured) / measured})
    errors = [float(r["error_ah"]) for r in results]
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else float("nan")
    mae = sum(abs(e) for e in errors) / len(errors) if errors else float("nan")
    return results, {"n": float(len(errors)), "capacity_rmse_ah": rmse, "capacity_mae_ah": mae}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("experimental_data_samsung_29e.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("model_output"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = BatteryModel()
    results, metrics = validate_capacity(model, read_benchmarks(args.data))
    print("Samsung INR18650-29E manufacturer capacity benchmark validation")
    for row in results:
        print(f"{row['benchmark']}: measured={row['measured_ah']:.3f} Ah, predicted={row['predicted_ah']:.3f} Ah, error={row['error_ah']:+.3f} Ah")
    print(f"Capacity RMSE: {metrics['capacity_rmse_ah']:.3f} Ah; MAE: {metrics['capacity_mae_ah']:.3f} Ah (n={int(metrics['n'])})")
    write_csv(args.output_dir / "validation.csv", results)  # type: ignore[arg-type]
    traces = model.simulate_discharge(1.0, ambient_c=23.0)
    write_csv(args.output_dir / "simulation_1c_23c.csv", traces)


if __name__ == "__main__":
    main()

