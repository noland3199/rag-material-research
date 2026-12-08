"""
schemas.py — Pydantic v2 domain models for materials science GraphRAG.

These schemas drive "schema-defined" extraction — the LLM is given the
exact shape of what we want and must populate it, rather than hallucinating
free-form entities.

Hierarchy
---------
  Material
    ├─ CrystalStructure
    ├─ ElectricalProperties  (superconductivity, bandgap, conductivity …)
    ├─ MechanicalProperties
    └─ SynthesisMethod

  Relation  (typed edge between two entities)
  ExtractionResult  (top-level wrapper returned by the LLM)
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ── Enumerations ─────────────────────────────────────────────────────────────

class CrystalSystem(str, Enum):
    CUBIC = "cubic"
    TETRAGONAL = "tetragonal"
    ORTHORHOMBIC = "orthorhombic"
    HEXAGONAL = "hexagonal"
    TRIGONAL = "trigonal"
    MONOCLINIC = "monoclinic"
    TRICLINIC = "triclinic"
    UNKNOWN = "unknown"


class MaterialClass(str, Enum):
    SUPERCONDUCTOR = "superconductor"
    SEMICONDUCTOR = "semiconductor"
    TOPOLOGICAL_INSULATOR = "topological_insulator"
    METAL = "metal"
    CERAMIC = "ceramic"
    POLYMER = "polymer"
    COMPOSITE = "composite"
    TWO_DIMENSIONAL = "two_dimensional"
    PEROVSKITE = "perovskite"
    HIGH_ENTROPY_ALLOY = "high_entropy_alloy"
    OTHER = "other"


class RelationType(str, Enum):
    SYNTHESIZED_BY = "synthesized_by"
    DOPED_WITH = "doped_with"
    HAS_PROPERTY = "has_property"
    EXHIBITS = "exhibits"
    DERIVED_FROM = "derived_from"
    COMPARED_TO = "compared_to"
    IMPROVES = "improves"
    INHIBITS = "inhibits"
    COEXISTS_WITH = "coexists_with"
    CHARACTERIZED_BY = "characterized_by"


# ── Sub-models ────────────────────────────────────────────────────────────────

class CrystalStructure(BaseModel):
    system: CrystalSystem = Field(
        default=CrystalSystem.UNKNOWN,
        description="Crystal system (cubic, tetragonal, …)",
    )
    space_group: Optional[str] = Field(
        None, description="Space group symbol, e.g. 'Fm-3m' or 'P4/mmm'"
    )
    lattice_parameters: Optional[dict[str, float]] = Field(
        None,
        description="Lattice constants in Angstroms, e.g. {'a': 3.82, 'c': 11.68}",
    )
    coordination_number: Optional[int] = None


class ElectricalProperties(BaseModel):
    critical_temperature_K: Optional[float] = Field(
        None, alias="Tc_K",
        description="Superconducting critical temperature in Kelvin",
    )
    critical_field_T: Optional[float] = Field(
        None, alias="Hc_T",
        description="Upper critical magnetic field in Tesla",
    )
    bandgap_eV: Optional[float] = Field(
        None, description="Electronic band gap in eV"
    )
    resistivity_ohm_cm: Optional[float] = Field(
        None, description="Electrical resistivity in Ω·cm at room temperature"
    )
    carrier_density_cm3: Optional[float] = Field(
        None, description="Charge carrier density in cm⁻³"
    )
    is_superconductor: bool = False
    is_topological: bool = False

    model_config = {"populate_by_name": True}


class MechanicalProperties(BaseModel):
    hardness_GPa: Optional[float] = None
    youngs_modulus_GPa: Optional[float] = None
    tensile_strength_MPa: Optional[float] = None
    fracture_toughness: Optional[float] = None


class SynthesisMethod(BaseModel):
    method_name: str = Field(
        description="E.g. 'solid-state reaction', 'chemical vapor deposition', 'arc melting'"
    )
    temperature_C: Optional[float] = Field(
        None, description="Synthesis temperature in Celsius"
    )
    pressure_GPa: Optional[float] = Field(
        None, description="Synthesis pressure in GPa"
    )
    atmosphere: Optional[str] = Field(
        None, description="E.g. 'argon', 'oxygen', 'vacuum'"
    )
    duration_hours: Optional[float] = None
    precursors: list[str] = Field(
        default_factory=list,
        description="List of precursor materials or chemicals used",
    )


# ── Primary entity ────────────────────────────────────────────────────────────

class Material(BaseModel):
    """
    Core entity representing a material discussed in a scientific paper.
    All fields are optional so partial extraction is still useful.
    """

    name: str = Field(description="Common name or formula, e.g. 'YBCO' or 'YBa₂Cu₃O₇₋δ'")
    formula: Optional[str] = Field(
        None, description="Chemical formula, e.g. 'YBa2Cu3O7'"
    )
    material_class: MaterialClass = Field(
        default=MaterialClass.OTHER,
        description="Broad class this material belongs to",
    )
    description: Optional[str] = Field(
        None, description="One-sentence summary of what makes this material notable"
    )
    year_discovered: Optional[int] = None
    crystal_structure: Optional[CrystalStructure] = None
    electrical: Optional[ElectricalProperties] = None
    mechanical: Optional[MechanicalProperties] = None
    synthesis: Optional[SynthesisMethod] = None
    dopants: list[str] = Field(
        default_factory=list,
        description="List of dopant elements or compounds",
    )
    applications: list[str] = Field(
        default_factory=list,
        description="Reported or potential applications",
    )
    source_paper_id: Optional[str] = Field(
        None, description="Paper ID this material was extracted from"
    )


# ── Relation entity ───────────────────────────────────────────────────────────

class Relation(BaseModel):
    """A typed, directed edge between two named entities."""

    source_entity: str = Field(description="Name of the source entity")
    target_entity: str = Field(description="Name of the target entity")
    relation_type: RelationType
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Extraction confidence 0–1",
    )
    evidence: Optional[str] = Field(
        None, description="Brief quote or paraphrase from the paper supporting this relation"
    )
    source_paper_id: Optional[str] = None


# ── Top-level extraction result ───────────────────────────────────────────────

class ExtractionResult(BaseModel):
    """
    The schema the LLM must return for each document chunk.
    Wrap materials + relations for the whole (or partial) document.
    """

    materials: list[Material] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    key_findings: list[str] = Field(
        default_factory=list,
        description="Up to 5 bullet-point key findings from the text, as plain strings",
    )
