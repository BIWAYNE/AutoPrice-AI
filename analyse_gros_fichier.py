#!/usr/bin/env python3
"""
Script d'analyse pour GROS fichiers CSV
Optimisé pour les datasets volumineux avec traitement par chunks

Usage: python analyse_gros_fichier.py

Auteurs: Cheick Dit Papa Diarra, Mouhamadou Thiam
Projet: INF4173 - Projet de synthèse
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime


def get_file_size(filepath):
    """Retourne la taille du fichier en MB"""
    size_bytes = os.path.getsize(filepath)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb


def analyze_large_csv(filepath, sample_size=10000, chunk_size=50000):
    """
    Analyse un gros fichier CSV de manière efficace
    
    Args:
        filepath: Chemin vers le fichier CSV
        sample_size: Nombre de lignes pour l'échantillon initial
        chunk_size: Taille des chunks pour le traitement
    """
    
    print("\n" + "="*80)
    print("  ANALYSE DE GROS FICHIER CSV - MÉTHODE OPTIMISÉE")
    print("="*80 + "\n")
    
    # Taille du fichier
    file_size_mb = get_file_size(filepath)
    print(f"📊 Taille du fichier: {file_size_mb:.2f} MB")
    
    if file_size_mb > 500:
        print("⚠️  ATTENTION: Fichier très volumineux (>500 MB)")
        print("   Utilisation du traitement par chunks recommandée\n")
    
    # ÉTAPE 1: Lire un petit échantillon pour comprendre la structure
    print("="*80)
    print("ÉTAPE 1: Lecture d'un échantillon pour analyse rapide")
    print("="*80 + "\n")
    
    try:
        # Lire seulement les premières lignes
        df_sample = pd.read_csv(filepath, nrows=sample_size)
        print(f"✅ Échantillon chargé: {len(df_sample)} lignes")
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {str(e)}")
        print("\n💡 Essai avec un encodage différent...")
        try:
            df_sample = pd.read_csv(filepath, nrows=sample_size, encoding='latin-1')
            print(f"✅ Échantillon chargé avec encoding latin-1: {len(df_sample)} lignes")
        except Exception as e2:
            print(f"❌ Impossible de charger le fichier: {str(e2)}")
            return
    
    # Informations de base
    print(f"\n📋 Structure du dataset:")
    print(f"   Colonnes: {len(df_sample.columns)}")
    print(f"   Types de données: {df_sample.dtypes.value_counts().to_dict()}")
    
    print(f"\n📝 Noms des colonnes ({len(df_sample.columns)}):")
    for i, col in enumerate(df_sample.columns, 1):
        dtype = df_sample[col].dtype
        unique = df_sample[col].nunique()
        print(f"   {i:2d}. {col:30s} - Type: {str(dtype):10s} - Uniques: {unique}")
    
    # ÉTAPE 2: Compter le nombre total de lignes (rapide)
    print("\n" + "="*80)
    print("ÉTAPE 2: Comptage du nombre total de lignes")
    print("="*80 + "\n")
    
    print("⏳ Comptage en cours (peut prendre quelques secondes)...")
    total_rows = sum(1 for _ in open(filepath, 'r', encoding='utf-8', errors='ignore')) - 1
    print(f"✅ Nombre total de lignes: {total_rows:,}")
    
    # Estimation mémoire
    memory_mb = df_sample.memory_usage(deep=True).sum() / (1024 * 1024)
    estimated_total_memory = (memory_mb / len(df_sample)) * total_rows
    print(f"\n💾 Estimation mémoire:")
    print(f"   Échantillon ({len(df_sample)} lignes): {memory_mb:.2f} MB")
    print(f"   Dataset complet estimé: {estimated_total_memory:.2f} MB")
    
    if estimated_total_memory > 2000:
        print(f"\n⚠️  Le dataset complet ({estimated_total_memory:.0f} MB) est trop gros pour la mémoire")
        print("   → Utilisation du traitement par chunks OBLIGATOIRE")
        use_chunks = True
    else:
        print(f"\n✅ Le dataset peut tenir en mémoire ({estimated_total_memory:.0f} MB)")
        use_chunks = False
    
    # ÉTAPE 3: Analyse des valeurs manquantes (sur échantillon)
    print("\n" + "="*80)
    print("ÉTAPE 3: Analyse des valeurs manquantes (échantillon)")
    print("="*80 + "\n")
    
    missing_counts = df_sample.isnull().sum()
    missing_pct = (missing_counts / len(df_sample)) * 100
    
    missing_df = pd.DataFrame({
        'Colonnes': missing_counts.index,
        'Manquantes': missing_counts.values,
        'Pourcentage': missing_pct.values
    })
    missing_df = missing_df[missing_df['Manquantes'] > 0].sort_values('Pourcentage', ascending=False)
    
    if len(missing_df) > 0:
        print("❌ Colonnes avec valeurs manquantes (dans l'échantillon):")
        print(missing_df.to_string(index=False))
    else:
        print("✅ Aucune valeur manquante détectée dans l'échantillon")
    
    # ÉTAPE 4: Identifier la variable cible (prix)
    print("\n" + "="*80)
    print("ÉTAPE 4: Identification de la variable cible (PRIX)")
    print("="*80 + "\n")
    
    price_cols = [col for col in df_sample.columns 
                  if any(keyword in col.lower() 
                        for keyword in ['price', 'prix', 'selling', 'sale', 'cost', 'valeur'])]
    
    if price_cols:
        print(f"✅ Colonnes de prix potentielles trouvées: {price_cols}")
        price_col = price_cols[0]
        
        print(f"\n📊 Statistiques de '{price_col}' (sur échantillon):")
        print(f"   Moyenne: {df_sample[price_col].mean():,.2f}")
        print(f"   Médiane: {df_sample[price_col].median():,.2f}")
        print(f"   Min: {df_sample[price_col].min():,.2f}")
        print(f"   Max: {df_sample[price_col].max():,.2f}")
        print(f"   Écart-type: {df_sample[price_col].std():,.2f}")
    else:
        print("⚠️  Aucune colonne de prix évidente trouvée")
        print("   Vérifiez manuellement quelle colonne représente le prix")
        price_col = None
    
    # ÉTAPE 5: Variables importantes
    print("\n" + "="*80)
    print("ÉTAPE 5: Analyse des types de variables")
    print("="*80 + "\n")
    
    numerical_cols = df_sample.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df_sample.select_dtypes(include=['object']).columns.tolist()
    
    print(f"📊 Variables numériques ({len(numerical_cols)}):")
    for col in numerical_cols[:10]:  # Afficher les 10 premières
        print(f"   • {col}")
    if len(numerical_cols) > 10:
        print(f"   ... et {len(numerical_cols) - 10} autres")
    
    print(f"\n📝 Variables catégorielles ({len(categorical_cols)}):")
    for col in categorical_cols[:10]:
        unique = df_sample[col].nunique()
        print(f"   • {col} ({unique} valeurs uniques)")
    if len(categorical_cols) > 10:
        print(f"   ... et {len(categorical_cols) - 10} autres")
    
    # ÉTAPE 6: Recommandations
    print("\n" + "="*80)
    print("ÉTAPE 6: RECOMMANDATIONS POUR LA SUITE")
    print("="*80 + "\n")
    
    print("📋 Stratégie recommandée pour votre gros dataset:")
    print()
    
    if use_chunks:
        print("   1. ✅ UTILISER LE TRAITEMENT PAR CHUNKS")
        print("      → Notebook: notebooks/02_exploration_chunks.ipynb")
        print("      → Script: analyse_par_chunks.py")
        print()
        print("   2. Créer un échantillon représentatif (10-20%)")
        print("      → Plus rapide pour l'exploration initiale")
        print("      → Fichier: data/processed/echantillon.csv")
        print()
        print("   3. Prétraiter et réduire la taille")
        print("      → Supprimer colonnes inutiles")
        print("      → Convertir types de données (int32 au lieu de int64)")
        print("      → Sauvegarder en format optimisé (parquet)")
    else:
        print("   1. ✅ Charger le dataset complet en mémoire")
        print("      → Utiliser le notebook standard")
        print("      → Notebook: notebooks/01_exploration_donnees.ipynb")
        print()
        print("   2. Optimiser les types de données si nécessaire")
        print("      → Réduire l'utilisation mémoire")
    
    print()
    print("   3. Nettoyer les données")
    print("      → Traiter les valeurs manquantes")
    print("      → Gérer les outliers")
    
    print()
    print("   4. Feature engineering")
    print("      → Créer nouvelles variables")
    print("      → Encoder variables catégorielles")
    
    # Sauvegarder le rapport
    print("\n" + "="*80)
    print("SAUVEGARDE DU RAPPORT")
    print("="*80 + "\n")
    
    os.makedirs('docs', exist_ok=True)
    
    rapport = {
        'timestamp': datetime.now().isoformat(),
        'fichier': filepath,
        'taille_mb': file_size_mb,
        'total_lignes': total_rows,
        'total_colonnes': len(df_sample.columns),
        'memoire_estimee_mb': estimated_total_memory,
        'use_chunks': use_chunks,
        'sample_size': len(df_sample),
        'variables_numeriques': numerical_cols,
        'variables_categorielles': categorical_cols,
        'colonne_prix': price_col,
        'valeurs_manquantes': missing_df.to_dict('records') if len(missing_df) > 0 else []
    }
    
    import json
    with open('docs/analyse_gros_fichier.json', 'w', encoding='utf-8') as f:
        json.dump(rapport, f, indent=4, ensure_ascii=False)
    
    print("✅ Rapport sauvegardé: docs/analyse_gros_fichier.json")
    
    # Sauvegarder l'échantillon
    sample_path = 'data/processed/echantillon.csv'
    os.makedirs('data/processed', exist_ok=True)
    df_sample.to_csv(sample_path, index=False)
    print(f"✅ Échantillon sauvegardé: {sample_path}")
    
    print("\n" + "="*80)
    print("  ANALYSE TERMINÉE!")
    print("="*80 + "\n")
    
    # Afficher les prochaines étapes
    print("🎯 PROCHAINES ÉTAPES:")
    if use_chunks:
        print("   1. Utiliser: python analyse_par_chunks.py")
        print("   2. OU travailler avec l'échantillon créé")
    else:
        print("   1. Lancer: jupyter notebook")
        print("   2. Ouvrir: notebooks/01_exploration_donnees.ipynb")
    print()


def main():
    """Fonction principale"""
    
    # Chercher le fichier CSV
    data_path = "data/raw/voitures_data.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ ERREUR: Le fichier {data_path} n'existe pas!")
        print("\n📋 Instructions:")
        print("   1. Placez votre fichier CSV dans le dossier data/raw/")
        print("   2. Renommez-le en 'voitures_data.csv'")
        print("   3. Relancez ce script\n")
        return
    
    analyze_large_csv(data_path, sample_size=10000, chunk_size=50000)


if __name__ == "__main__":
    main()
