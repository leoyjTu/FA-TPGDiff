import logging

logger = logging.getLogger("base")


def create_model(opt, stage1_checkpoint):
    model = opt["model"]

    if model == "denoising":
        from .denoising_model import DenoisingModel as M
    else:
        raise NotImplementedError("Model [{:s}] not recognized.".format(model))
    m = M(opt, stage1_checkpoint)
    logger.info("Model [{:s}] is created.".format(m.__class__.__name__))
    return m
