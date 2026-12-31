from pydantic import BaseModel


class HardwareCfg(BaseModel):
    DEVICE: str
    NUM_WORKERS: int
    AMP: bool


class ModelCfg(BaseModel):
    NAME: str
    BACKBONE: str
    NUM_ANCHORS: int | list[int]
    SCALE: int | list[int]
    CLASSIFIER_PATH: str
    DETECTOR_PATH: str
    ANCHORS_PATH: str


class OptimizerCfg(BaseModel):
    TYPE: str
    LR: float
    DECAY: float
    MOMENTUM: float


class SaveCfg(BaseModel):
    DIR: str
    INTERVAL: int


class TrainingCfg(BaseModel):
    IMAGE_SIZE: int
    BATCH_SIZE: int
    ACC_ITER: int
    OPTIM: OptimizerCfg
    START_EPOCH: int
    END_EPOCH: int
    SAVE: SaveCfg


class DetectorTrainingCfg(TrainingCfg):
    MULTISCALE: bool


class FinetuneCfg(BaseModel):
    EPOCH: int
    BATCH_SIZE: int
    IMAGE_SIZE: int


class ClassifierTrainingCfg(TrainingCfg):
    FINETUNE: FinetuneCfg


class TrainingCfgs(BaseModel):
    DETECTOR: DetectorTrainingCfg
    CLASSIFIER: ClassifierTrainingCfg


class PostProcessParameter(BaseModel):
    confluence_threshold: float = 0.5  # confluence, confluence_nms
    gaussian: bool = False  # confluence, confluence_nms
    sigma: float = 0.5  # soft nms, gaussian confluence
    beta: float = 1  # diou


class InferenceCfg(BaseModel):
    method: str
    conf_threshold: float
    nms_threshold: float
    postprocess_parameter: PostProcessParameter | None = None


class Setting(BaseModel):
    HARDWARE: HardwareCfg
    MODEL: ModelCfg
    TRAIN: TrainingCfgs
    INFERENCE: InferenceCfg
