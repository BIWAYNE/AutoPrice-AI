#!/usr/bin/env python3
"""
Script de traitement par CHUNKS pour gros fichiers CSV
Permet d'analyser des datasets qui ne tiennent pas en mémoire

Usage: python analyse_par_chunks.py

Auteurs: Cheick Dit Papa Diarra, Mouhamadou Thiam
Projet: INF4173 - Projet de synthèse
"""

import pandas as pd
import numpy as np
import os
from tqdm import tqdm


def analyze_by_chunks(filepath, chunk_size=50000):
    """
    Analyse un fichier CSV par chunks (morceaux)
    
    Args:
        filepath: Chemin vers le fichier CSV
        chunk_size: Nombre de lignes par chunk
    """
    
    print("\n" + "="*80)
    print("  ANALYSE PAR CHUNKS - TRAITEMENT DE GROS FICHIERS")
    print("="*80 + "\n")
    
    # Compter le nombre total de lignes
    print("⏳ Comptage du nombre de lignes...")
    total_rows = sum(1 for _ in open(filepath, 'r', encoding='utf-8', errors='ignore')) - 1
    print(f"✅ Total de lignes: {total_rows:,}")
    
    # Calculer le nombre de chunks
    n_chunks = (total_rows // chunk_size) + 1
    print(f"📊 Nombre de chunks à traiter: {n_chunks}")
    print(f"📦 Taille de chaque chunk: {chunk_size:,} lignes\n")
    
    # Initialiser les accumulateurs
    stats = {
        'total_rows': 0,
        'column_types': None,
        'missing_values': None,
        'numerical_stats': {},
        'categorical_stats': {}
    }
    
    # ÉTAPE 1: Traiter chunk par chunk
    print("="*80)
    print("TRAITEMENT DES CHUNKS")
    print("="*80 + "\n")
    
    chunk_iterator = pd.read_csv(filepath, chunksize=chunk_size, low_memory=False)
    
    first_chunk = True
    
    for i, chunk in enumerate(tqdm(chunk_iterator, total=n_chunks, desc="Traitement"), 1):
        
        stats['total_rows'] += len(chunk)
        
        # Sur le premier chunk, initialiser les structures
        if first_chunk:
            stats['column_types'] = chunk.dtypes.to_dict()
            stats['columns'] = list(chunk.columns)
            
            # Initialiser les compteurs de valeurs manquantes
            stats['missing_values'] = {col: 0 for col in chunk.columns}
            
            # Identifier les colonnes numériques et catégorielles
            numerical_cols = chunk.select_dtypes(include=['int64', 'float64']).columns.tolist()
            categorical_cols = chunk.select_dtypes(include=['object']).columns.tolist()
            
            # Initialiser les stats pour colonnes numériques
            for col in numerical_cols:
                stats['numerical_stats'][col] = {
                    'sum': 0,
                    'sum_sq': 0,  # Pour calculer l'écart-type
                    'min': float('inf'),
                    'max': float('-inf'),
                    'count': 0
                }
            
            # Initialiser les stats pour colonnes catégorielles
            for col in categorical_cols:
                stats['categorical_stats'][col] = {
                    'value_counts': {},
                    'unique_count': set()
                }
            
            first_chunk = False
        
        # Compter les valeurs manquantes
        for col in chunk.columns:
            stats['missing_values'][col] += chunk[col].isnull().sum()
        
        # Mettre à jour les stats numériques
        for col in numerical_cols:
            valid_data = chunk[col].dropna()
            if len(valid_data) > 0:
                stats['numerical_stats'][col]['sum'] += valid_data.sum()
                stats['numerical_stats'][col]['sum_sq'] += (valid_data ** 2).sum()
                stats['numerical_stats'][col]['min'] = min(stats['numerical_stats'][col]['min'], valid_data.min())
                stats['numerical_stats'][col]['max'] = max(stats['numerical_stats'][col]['max'], valid_data.max())
                stats['numerical_stats'][col]['count'] += len(valid_data)
        
        # Mettre à jour les stats catégorielles (limité aux top valeurs)
        for col in categorical_cols:
            value_counts = chunk[col].value_counts()
            for value, count in value_counts.items():
                if value in stats['categorical_stats'][col]['value_counts']:
                    stats['categorical_stats'][col]['value_counts'][value] += count
                else:
                    # Garder seulement les top 100 valeurs pour économiser mémoire
                    if len(stats['categorical_stats'][col]['value_counts']) < 100:
                        stats['categorical_stats'][col]['value_counts'][value] = count
            
            # Compter les valeurs uniques (approximatif)
            stats['categorical_stats'][col]['unique_count'].update(chunk[col].dropna().unique())
    
    print("\n✅ Traitement terminé!\n")
    
    # ÉTAPE 2: Calculer les statistiques finales
    print("="*80)
    print("STATISTIQUES FINALES")
    print("="*80 + "\n")
    
    print(f"📊 Nombre total de lignes traitées: {stats['total_rows']:,}")
    print(f"📋 Nombre de colonnes: {len(stats['columns'])}\n")
    
    # Valeurs manquantes
    print("❌ VALEURS MANQUANTES:")
    missing_df = pd.DataFrame([
        {'Colonne': col, 'Manquantes': count, 'Pourcentage': (count / stats['total_rows']) * 100}
        for col, count in stats['missing_values'].items()
        if count > 0
    ]).sort_values('Pourcentage', ascending=False)
    
    if len(missing_df) > 0:
        print(missing_df.to_string(index=False))
    else:
        print("✅ Aucune valeur manquante")
    
    print("\n")
    
    # Statistiques numériques
    print("📊 STATISTIQUES NUMÉRIQUES:")
    for col, data in stats['numerical_stats'].items():
        if data['count'] > 0:
            mean = data['sum'] / data['count']
            variance = (data['sum_sq'] / data['count']) - (mean ** 2)
            std = np.sqrt(variance) if variance > 0 else 0
            
            print(f"\n{col}:")
            print(f"   Moyenne: {mean:,.2f}")
            print(f"   Écart-type: {std:,.2f}")
            print(f"   Min: {data['min']:,.2f}")
            print(f"   Max: {data['max']:,.2f}")
            print(f"   Nombre de valeurs: {data['count']:,}")
    
    print("\n")
    
    # Statistiques catégorielles
    print("📝 STATISTIQUES CATÉGORIELLES:")
    for col, data in stats['categorical_stats'].items():
        print(f"\n{col}:")
        print(f"   Valeurs uniques (approximatif): {len(data['unique_count']):,}")
        
        # Top 5 valeurs
        if data['value_counts']:
            top_values = sorted(data['value_counts'].items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"   Top 5 valeurs:")
            for value, count in top_values:
                pct = (count / stats['total_rows']) * 100
                print(f"      • {value}: {count:,} ({pct:.1f}%)")
    
    # ÉTAPE 3: Sauvegarder les résultats
    print("\n" + "="*80)
    print("SAUVEGARDE DES RÉSULTATS")
    print("="*80 + "\n")
    
    os.makedirs('docs', exist_ok=True)
    
    # Créer un rapport résumé
    rapport = {
        'total_lignes': stats['total_rows'],
        'total_colonnes': len(stats['columns']),
        'colonnes': stats['columns'],
        'valeurs_manquantes': stats['missing_values'],
        'stats_numeriques': {
            col: {
                'moyenne': data['sum'] / data['count'] if data['count'] > 0 else None,
                'min': data['min'] if data['min'] != float('inf') else None,
                'max': data['max'] if data['max'] != float('-inf') else None,
                'count': data['count']
            }
            for col, data in stats['numerical_stats'].items()
        },
        'stats_categorielles': {
            col: {
                'unique_approx': len(data['unique_count']),
                'top_values': dict(sorted(data['value_counts'].items(), 
                                        key=lambda x: x[1], reverse=True)[:10])
            }
            for col, data in stats['categorical_stats'].items()
        }
    }
    
    import json
    with open('docs/rapport_chunks.json', 'w', encoding='utf-8') as f:
        json.dump(rapport, f, indent=4, ensure_ascii=False)
    
    print("✅ Rapport sauvegardé: docs/rapport_chunks.json")
    
    print("\n" + "="*80)
    print("  ANALYSE PAR CHUNKS TERMINÉE!")
    print("="*80 + "\n")
    
    print("🎯 PROCHAINES ÉTAPES:")
    print("   1. Consulter le rapport: docs/rapport_chunks.json")
    print("   2. Décider quelles colonnes garder/supprimer")
    print("   3. Créer un dataset nettoyé plus petit")
    print("   4. Continuer avec l'entraînement du modèle\n")


def create_sample_from_chunks(filepath, sample_pct=0.1, output_path='data/processed/echantillon.csv'):
    """
    Crée un échantillon représentatif à partir d'un gros fichier
    
    Args:
        filepath: Chemin vers le fichier CSV
        sample_pct: Pourcentage de lignes à garder (0.1 = 10%)
        output_path: Chemin de sortie
    """
    
    print("\n" + "="*80)
    print("  CRÉATION D'UN ÉCHANTILLON REPRÉSENTATIF")
    print("="*80 + "\n")
    
    print(f"📊 Pourcentage d'échantillonnage: {sample_pct * 100}%")
    
    # Compter les lignes
    total_rows = sum(1 for _ in open(filepath, 'r', encoding='utf-8', errors='ignore')) - 1
    target_rows = int(total_rows * sample_pct)
    
    print(f"📈 Total de lignes: {total_rows:,}")
    print(f"🎯 Lignes cibles: {target_rows:,}\n")
    
    print("⏳ Échantillonnage en cours...")
    
    # Lire le fichier et échantillonner
    df_sample = pd.read_csv(
        filepath, 
        skiprows=lambda i: i > 0 and np.random.random() > sample_pct,
        low_memory=False
    )
    
    print(f"✅ Échantillon créé: {len(df_sample):,} lignes")
    
    # Sauvegarder
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_sample.to_csv(output_path, index=False)
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✅ Échantillon sauvegardé: {output_path}")
    print(f"💾 Taille: {file_size:.2f} MB\n")
    
    return df_sample


def main():
    """Fonction principale"""
    
    data_path = "data/raw/voitures_data.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ ERREUR: Le fichier {data_path} n'existe pas!")
        return
    
    print("Choisissez une option:")
    print("1. Analyse complète par chunks")
    print("2. Créer un échantillon (10%)")
    print("3. Créer un échantillon (20%)")
    print("4. Les deux")
    
    choice = input("\nVotre choix (1-4): ").strip()
    
    if choice == "1":
        analyze_by_chunks(data_path)
    elif choice == "2":
        create_sample_from_chunks(data_path, sample_pct=0.1)
    elif choice == "3":
        create_sample_from_chunks(data_path, sample_pct=0.2)
    elif choice == "4":
        analyze_by_chunks(data_path)
        create_sample_from_chunks(data_path, sample_pct=0.1)
    else:
        print("❌ Choix invalide")


if __name__ == "__main__":
    main()
