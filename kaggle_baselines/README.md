# Detection Kaggle training

The four notebooks use the local P04 Train/Validation release and the optimizer, schedule, and evaluation configuration from the running combined RetinaNet baseline. Mount one full Dataset and this source bundle in each notebook.

The default session verifies image and annotation checksums and runs a pretrained smoke test. The bundled Torchvision weight files are read from the attached Dataset with Internet disabled. The requirements are part of Kaggle's standard GPU image.

Use KAGGLE_SETUP_GUIDE.md in the staging directory for mounting, formal runs, checkpoint output, resume and downloading results.
