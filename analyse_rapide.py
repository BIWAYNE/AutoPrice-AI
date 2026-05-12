#!/usr/bin/env python3
"""
Script d'analyse rapide des données automobiles

Usage: python analyse_rapide.py

Auteurs: Cheick Dit Papa Diarra, Mouhamadou Thiam
Projet: INF4173 - Projet de synthèse
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from utils import (
    load_data, 
    analyze_missing_values, 
    get_data_summary,
    save_summary_to_json,
    print_section_header
)


def main():
    """Fonction principale d'analyse rapide"""
    
    print("\n" + "="*80)
    print("  ANALYSE RAPIDE DES DONNÉES - PROJET DE SYNTHÈSE")
    print("  Estimation du Prix des Voitures d'Occasion au Québec")
    print("="*80 + "\n")
    
    # Chemin du fichier de données
    data_path = "data/raw/voitures_data.csv"
    
    # Vérifier si le fichier existe
    if not os.path.exists(data_path):
        print(f"❌ ERREUR: Le fichier {data_path} n'existe pas!")
        print("\n📋 Instructions:")
        print("   1. Placez votre fichier CSV dans le dossier data/raw/")
        print("   2. Renommez-le en 'voitures_data.csv'")
        print("   3. Relancez ce script\n")
        return
    
    # Charger les données
    print_section_header("1. CHARGEMENT DES DONNÉES")
    try:
        df = load_data(data_path)
    except Exception as e:
        print(f"❌ Impossible de charger les données: {str(e)}")
        return
    
    # Aperçu général
    print_section_header("2. APERÇU GÉNÉRAL")
    print(f"📊 Dimensions: {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print(f"💾 Mémoire utilisée: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\n📋 Colonnes disponibles ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2d}. {col} ({df[col].dtype})")
    
    # Premières lignes
    print_section_header("3. PREMIÈRES LIGNES")
    print(df.head(5))
    
    # Types de variables
    print_section_header("4. TYPES DE VARIABLES")
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\n📊 Variables numériques ({len(numerical_cols)}):")
    for col in numerical_cols:
        print(f"   • {col}")
    
    print(f"\n📝 Variables catégorielles ({len(categorical_cols)}):")
    for col in categorical_cols:
        print(f"   • {col} ({df[col].nunique()} valeurs uniques)")
    
    # Valeurs manquantes
    print_section_header("5. ANALYSE DES VALEURS MANQUANTES")
    missing_df = analyze_missing_values(df)
    
    # Statistiques descriptives des variables numériques
    print_section_header("6. STATISTIQUES DESCRIPTIVES (Variables numériques)")
    if len(numerical_cols) > 0:
        print(df[numerical_cols].describe().T)
    
    # Identifier la colonne de prix
    print_section_header("7. IDENTIFICATION DE LA VARIABLE CIBLE (PRIX)")
    price_cols = [col for col in df.columns if 'price' in col.lower() or 'prix' in col.lower()]
    
    if price_cols:
        print(f"✅ Colonnes de prix trouvées: {price_cols}")
        price_col = price_cols[0]
        print(f"\n📊 Statistiques de {price_col}:")
        print(f"   Moyenne: {df[price_col].mean():,.2f}")
        print(f"   Médiane: {df[price_col].median():,.2f}")
        print(f"   Min: {df[price_col].min():,.2f}")
        print(f"   Max: {df[price_col].max():,.2f}")
        print(f"   Écart-type: {df[price_col].std():,.2f}")
    else:
        print("⚠️  Aucune colonne de prix évidente trouvée.")
        print("    Vérifiez manuellement quelle colonne représente le prix.")
    
    # Génération et sauvegarde du résumé
    print_section_header("8. GÉNÉRATION DU RAPPORT")
    summary = get_data_summary(df)
    
    # Créer le dossier docs s'il n'existe pas
    os.makedirs('docs', exist_ok=True)
    
    # Sauvegarder le résumé
    save_summary_to_json(summary, 'docs/rapport_analyse_rapide.json')
    
    # Recommandations
    print_section_header("9. RECOMMANDATIONS POUR LA SUITE")
    print("\n✅ Prochaines étapes suggérées:")
    print("   1. Ouvrir le notebook: notebooks/01_exploration_donnees.ipynb")
    print("   2. Adapter le notebook à vos colonnes spécifiques")
    print("   3. Effectuer des visualisations approfondies")
    print("   4. Documenter vos observations")
    print("   5. Planifier le prétraitement des données\n")
    
    # Checklist
    total_issues = 0
    print("📋 Checklist de qualité des données:")
    
    # Valeurs manquantes
    missing_count = df.isnull().sum().sum()
    if missing_count == 0:
        print("   ✅ Aucune valeur manquante")
    else:
        print(f"   ⚠️  {missing_count} valeurs manquantes à traiter")
        total_issues += 1
    
    # Taille du dataset
    if len(df) >= 1000:
        print(f"   ✅ Taille du dataset adéquate ({len(df)} lignes)")
    else:
        print(f"   ⚠️  Dataset petit ({len(df)} lignes) - considérer plus de données")
        total_issues += 1
    
    # Variables numériques
    if len(numerical_cols) >= 3:
        print(f"   ✅ Suffisamment de variables numériques ({len(numerical_cols)})")
    else:
        print(f"   ⚠️  Peu de variables numériques ({len(numerical_cols)})")
        total_issues += 1
    
    # Variable cible
    if price_cols:
        print("   ✅ Variable cible (prix) identifiée")
    else:
        print("   ⚠️  Variable cible à identifier manuellement")
        total_issues += 1
    
    print(f"\n{'='*80}")
    if total_issues == 0:
        print("  ✅ Vos données semblent en bon état pour commencer l'analyse!")
    else:
        print(f"  ⚠️  {total_issues} point(s) d'attention identifié(s) - voir ci-dessus")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
