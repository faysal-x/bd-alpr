"""
Helper script to download the FSRCNN_x3.pb super-resolution model.
Run once before using neural super-resolution.
"""
import os
import urllib.request
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

URL = "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x3.pb"
DEST = os.path.join(os.path.dirname(__file__), "FSRCNN_x3.pb")


def download() -> None:
    if os.path.isfile(DEST):
        logger.info("Model already exists at %s", DEST)
        return
    logger.info("Downloading FSRCNN_x3.pb from %s ...", URL)
    try:
        urllib.request.urlretrieve(URL, DEST)
        logger.info("Downloaded to %s", DEST)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        logger.info(
            "You can manually download the model from "
            "https://github.com/Saafke/FSRCNN_Tensorflow/tree/master/models"
        )


if __name__ == "__main__":
    download()
