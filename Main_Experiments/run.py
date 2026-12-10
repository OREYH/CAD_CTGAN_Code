"""Refit the prediction models on the archived main-study CTGAN samples."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'Supplementary_Analyses'))

from main import main


if __name__ == '__main__':
    main(main_study=True)
