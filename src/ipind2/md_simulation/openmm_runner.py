"""
Standalone OpenMM MD runner — executed *inside the MD conda environment* (``ipind-md``), not the main env.

    python openmm_runner.py --smiles "CCCC..." --ns 1.0 --out traj.npz [--platform auto|CUDA|OpenCL|CPU] [--workdir DIR]

Model (be explicit about what this is):
  * force field: OpenFF 2.2.0 "Sage" (SMIRNOFF) applied through OpenFF Interchange;
  * partial charges: RDKit **Gasteiger** (AM1-BCC needs AmberTools, which has no Windows build) —
    cruder than the usual AM1-BCC; electrostatics-sensitive results (zwitterions, quats) are less reliable;
  * solvent: **implicit** OBC2 generalized Born (element-based radii/scale, mbondi2-like), not explicit water;
  * single solute molecule: this is a conformational/dynamics test of one lipid or polymer chain, **not**
    a self-assembled nanoparticle or a binding free-energy calculation;
  * Langevin (middle) integrator, 310 K, 2 fs, H-bond constraints.

Unsupported elements (e.g. Au, Fe, Si, Zn) are rejected: Sage has no parameters for them.
"""

import argparse
import json
import sys
import time

import numpy as np

SUPPORTED = {"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
# mbondi2-like radii (nm) and OBC2 screening scale factors by element
GB_RADIUS_NM = {"H": 0.12, "C": 0.17, "N": 0.155, "O": 0.15, "S": 0.18, "P": 0.185, "F": 0.15, "Cl": 0.17, "Br": 0.185, "I": 0.198}
GB_SCALE = {"H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "S": 0.96, "P": 0.86, "F": 0.88, "Cl": 0.80, "Br": 0.80, "I": 0.80}


def build_system(smiles: str):
    import openmm
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    bad = sorted({a.GetSymbol() for a in mol.GetAtoms()} - SUPPORTED)
    if bad:
        raise ValueError(f"elements without Sage parameters: {bad}")

    molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    molecule.generate_conformers(n_conformers=1)
    molecule.assign_partial_charges("gasteiger")
    force_field = ForceField("openff-2.2.0.offxml")
    interchange = Interchange.from_smirnoff(force_field, [molecule], charge_from_molecules=[molecule])
    system = interchange.to_openmm(combine_nonbonded_forces=True)
    positions = interchange.positions.to_openmm()

    # add implicit solvent (OBC2) using the nonbonded charges
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    gb = openmm.GBSAOBCForce()
    gb.setSolventDielectric(78.5)
    gb.setSoluteDielectric(1.0)
    elements = [a.symbol for a in molecule.atoms]
    for index, element in enumerate(elements):
        charge, _, _ = nonbonded.getParticleParameters(index)
        gb.addParticle(charge, GB_RADIUS_NM[element], GB_SCALE[element])
    system.addForce(gb)
    bonds = [(b.atom1_index, b.atom2_index) for b in molecule.bonds]
    return system, positions, molecule, elements, bonds


def pick_platform(name: str) -> str:
    """'auto' prefers CUDA, then OpenCL, then CPU (whatever this OpenMM build actually offers)."""
    import openmm

    available = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if name != "auto":
        if name not in available:
            raise ValueError(f"platform {name!r} not available; this OpenMM offers {available}")
        return name
    for candidate in ("CUDA", "OpenCL", "CPU"):
        if candidate in available:
            return candidate
    return available[0]


def run(smiles: str, ns: float, out: str, platform_name: str, report_ps: float, equil_ps: float, seed: int,
        workdir: str = None, segment_ns: float = 1.0):
    """
    Resumable production run.

    State lives in ``workdir`` (a temp dir if None): after equilibration and after every ``segment_ns`` of
    production, the full OpenMM state (positions, velocities, integrator) is checkpointed together with the frames
    of that segment. Re-running with the same ``workdir`` continues where it stopped; asking for a larger ``ns``
    *extends* a finished run. The output ``.npz`` is assembled from all segments.
    """
    import os
    import tempfile

    import openmm
    from openmm import unit

    platform_name = pick_platform(platform_name)
    work = workdir or tempfile.mkdtemp(prefix="ipind_md_")
    os.makedirs(work, exist_ok=True)
    progress_path = os.path.join(work, "progress.json")
    state_path = os.path.join(work, "state.xml")

    system, positions, molecule, elements, bonds = build_system(smiles)
    integrator = openmm.LangevinMiddleIntegrator(310 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(seed)
    platform = openmm.Platform.getPlatformByName(platform_name)
    properties = {"Precision": "mixed"} if platform_name in ("CUDA", "OpenCL") else {}

    topology = openmm.app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("MOL", chain)
    atoms = [topology.addAtom(e, openmm.app.Element.getBySymbol(e), residue) for e in elements]
    for i, j in bonds:
        topology.addBond(atoms[i], atoms[j])
    simulation = openmm.app.Simulation(topology, system, integrator, platform, properties)

    dt_ps = 0.002
    steps_per_frame = max(int(round(report_ps / dt_ps)), 1)
    frames_per_segment = max(int(round(segment_ns * 1000.0 / report_ps)), 1)
    total_frames = max(int(round(ns * 1000.0 / report_ps)), 1)

    if os.path.exists(progress_path):
        with open(progress_path) as handle:
            progress = json.load(handle)
        if progress["smiles"] != smiles or progress["seed"] != seed or progress["report_ps"] != report_ps:
            raise ValueError("workdir belongs to a different run (smiles/seed/report_ps differ); use a fresh workdir")
        simulation.loadState(state_path)
        progress["restarts"] += 1
    else:
        simulation.context.setPositions(positions)
        start_energy = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        simulation.minimizeEnergy(maxIterations=2000)
        minimized = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        simulation.context.setVelocitiesToTemperature(310 * unit.kelvin, seed)
        simulation.step(int(equil_ps / dt_ps))
        simulation.saveState(state_path)
        progress = {"smiles": smiles, "seed": seed, "report_ps": report_ps, "frames_done": 0, "segments": 0,
                    "production_wall_seconds": 0.0, "energy_start_kcal": start_energy,
                    "energy_minimized_kcal": minimized, "restarts": 0}
        with open(progress_path, "w") as handle:
            json.dump(progress, handle)

    while progress["frames_done"] < total_frames:
        n_frames = min(frames_per_segment, total_frames - progress["frames_done"])
        frames, energies = [], []
        started = time.perf_counter()
        for _ in range(n_frames):
            simulation.step(steps_per_frame)
            state = simulation.context.getState(getPositions=True, getEnergy=True)
            frames.append(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom))
            energies.append(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        wall = time.perf_counter() - started
        chunk = np.asarray(frames, dtype=np.float32)
        if not (np.isfinite(chunk).all() and np.isfinite(energies).all()):
            raise RuntimeError("non-finite coordinates/energies: simulation blew up")
        # Order matters: segment data first, then state, then progress — a crash in between can never leave
        # progress.json ahead of the data it points to (worst case one segment is recomputed).
        np.savez_compressed(os.path.join(work, f"seg_{progress['segments']:05d}.npz"), coords=chunk, energies=np.asarray(energies))
        simulation.saveState(state_path)
        progress["frames_done"] += n_frames
        progress["segments"] += 1
        progress["production_wall_seconds"] += wall
        with open(progress_path, "w") as handle:
            json.dump(progress, handle)
        print(f"[segment {progress['segments']}] {progress['frames_done'] * report_ps / 1000.0:.3f} ns done", file=sys.stderr, flush=True)
        if os.environ.get("IPIND_MD_FAIL_AFTER_SEGMENTS") == str(progress["segments"]):  # test hook: simulate a crash
            raise SystemExit(99)

    parts = []
    for k in range(progress["segments"]):
        with np.load(os.path.join(work, f"seg_{k:05d}.npz")) as segment:
            parts.append((segment["coords"], segment["energies"]))
    coords = np.concatenate([p[0] for p in parts])
    energies = np.concatenate([p[1] for p in parts])
    simulated_ns = coords.shape[0] * report_ps / 1000.0
    wall = progress["production_wall_seconds"]
    meta = {
        "engine": "openmm", "version": openmm.__version__, "platform": platform_name,
        "forcefield": "openff-2.2.0 (Sage) + Gasteiger charges + OBC2 implicit solvent",
        "temperature_k": 310, "dt_fs": 2, "equilibration_ps": equil_ps, "frame_interval_ps": report_ps,
        "simulated_ns": simulated_ns, "wall_seconds": wall,
        "ns_per_day": simulated_ns / wall * 86400.0 if wall > 0 else None,
        "n_atoms": len(elements), "energy_start_kcal": progress["energy_start_kcal"],
        "energy_minimized_kcal": progress["energy_minimized_kcal"],
        "finite": True, "seed": seed, "segments": progress["segments"], "restarts": progress["restarts"],
    }
    np.savez_compressed(out, coords=coords, energies=energies, elements=np.asarray(elements),
                        bonds=np.asarray(bonds, dtype=np.int32), meta=json.dumps(meta))
    print(json.dumps(meta))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--ns", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--platform", default="auto", help="auto | CUDA | OpenCL | CPU")
    parser.add_argument("--report-ps", type=float, default=10.0)
    parser.add_argument("--equil-ps", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workdir", default=None, help="persistent dir for checkpoints (resume/extend)")
    parser.add_argument("--segment-ns", type=float, default=1.0)
    args = parser.parse_args()
    try:
        run(args.smiles, args.ns, args.out, args.platform, args.report_ps, args.equil_ps, args.seed,
            args.workdir, args.segment_ns)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
