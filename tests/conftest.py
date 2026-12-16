"""Les tests tournent sur CPU, même sur une machine avec GPU (Kaggle : 2 T4).

Les GPU sont masqués AVANT tout import de torch : sinon l'entraînement refuse de
démarrer avec plusieurs GPU visibles (garde-fou de D037), et les tests ne sont plus
« rapides, sans GPU » (consignes de l'agent). scripts/train/train.py, lui, garde un seul GPU.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
