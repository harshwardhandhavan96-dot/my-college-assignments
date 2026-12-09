# Computer Vision & Image Processing Lab: Ready-to-run package

Each experiment has its OWN folder (exp1 ... exp7) containing the script, the
sample data it needs, and a README with step-by-step instructions.

## One-time setup (VS Code)
1. Install Python 3.10-3.12 (tick "Add Python to PATH") and VS Code + the Python extension.
2. Unzip this folder, then in VS Code: File > Open Folder > ComputerVisionLab.
3. Open the terminal (Ctrl+`) and run:
       python -m venv venv
       venv\Scripts\activate            (Windows)   |   source venv/bin/activate (Mac/Linux)
4. Ctrl+Shift+P > "Python: Select Interpreter" > choose the one inside venv.
5. Install packages:
       python -m pip install --upgrade pip
       python -m pip install opencv-python numpy matplotlib pillow scikit-image
   Install the heavy ones only when you reach their experiment:
       Exp 4:  python -m pip install ultralytics
       Exp 5:  torch + torchvision from pytorch.org (pick your OS / pip / CPU)
       Exp 6:  python -m pip install deepface tf-keras

## Running an experiment
    cd exp1
    python experiment1.py
(Always cd into the experiment's folder first, so the script finds its input files.)

Sample-data credits: moon image (scikit-image), building/vtest video (OpenCV
samples, Apache-2.0), bus/zidane images (Ultralytics assets). Use them for lab practice.
