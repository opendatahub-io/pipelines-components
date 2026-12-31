import os

DEFAULT_AUTOML_IMAGE = "quay.io/opendatahub/odh-automl:odh-stable"
DEFAULT_AUTOML_MULTIMODAL_IMAGE = "quay.io/opendatahub/odh-automl-multimodal:odh-stable"
DEFAULT_AUTORAG_IMAGE = "quay.io/opendatahub/odh-autorag:odh-stable"
DEFAULT_AUTORAG_INFERENCE_IMAGE = "quay.io/opendatahub/odh-autorag-inference:odh-stable"

AUTOML_IMAGE = os.getenv("RELATED_IMAGE_ODH_AUTOML_IMAGE", DEFAULT_AUTOML_IMAGE)
AUTOML_MULTIMODAL_IMAGE = (
    os.getenv("RELATED_IMAGE_ODH_AUTOML_MULTIMODAL_IMAGE", "").strip() or DEFAULT_AUTOML_MULTIMODAL_IMAGE
)
AUTORAG_IMAGE = os.getenv("RELATED_IMAGE_ODH_AUTORAG_IMAGE", DEFAULT_AUTORAG_IMAGE)
AUTORAG_INFERENCE_IMAGE = os.getenv("RELATED_IMAGE_ODH_AUTORAG_INFERENCE_IMAGE") or DEFAULT_AUTORAG_INFERENCE_IMAGE

DEFAULT_RAY_RAG_BASE_IMAGE = (
    "registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9"
    "@sha256:f9844dc150592a9f196283b3645dda92bd80dfdb3d467fa8725b10267ea5bdbc"
)
RAY_RAG_BASE_IMAGE = os.getenv("RELATED_IMAGE_RAG_BASE_RUNTIME", DEFAULT_RAY_RAG_BASE_IMAGE)
