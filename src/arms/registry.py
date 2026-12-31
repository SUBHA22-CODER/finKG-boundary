from src.arms.base import ArmResources, ExperimentalArm
from src.arms.llm_kg_rag import LLMKGRAGArm
from src.arms.llm_only import LLMOnlyArm
from src.arms.sentic_kg_rag import ScaffoldKGRAGArm, SenticKGRAGArm
from src.arms.vector_rag import VectorRAGArm
from src.schemas import ARM_NAMES

ARM_CLASSES = {
    arm.name: arm
    for arm in (LLMOnlyArm, VectorRAGArm, LLMKGRAGArm, ScaffoldKGRAGArm, SenticKGRAGArm)
}


def parse_arm_names(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(ARM_NAMES)
    requested = {name.strip() for name in value.split(",") if name.strip()}
    unknown = requested - set(ARM_NAMES)
    if unknown or not requested:
        raise ValueError(f"Unknown arms {sorted(unknown)}. Choose from {', '.join(ARM_NAMES)} or all.")
    return [name for name in ARM_NAMES if name in requested]


def create_arms(names: list[str], resources: ArmResources) -> list[ExperimentalArm]:
    return [ARM_CLASSES[name](resources) for name in names]
