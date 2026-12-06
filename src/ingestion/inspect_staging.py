import os
from pathlib import Path

# On remonte de 2 niveaux depuis src/ingestion/ pour atteindre la racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def inspect_project_data():
    print("=" * 60)
    print(" INSPECTION DES FICHIERS DANS LE PROJET")
    print("=" * 60)
    print(f"Racine du projet : {PROJECT_ROOT}\n")

    folders_to_check = [
        "data",
        "data/staging",
        "data/all",
        "data/valid",
        "data/invalid",
        "data/duplicates",
        "datasets",
        "staging"
    ]

    found_any = False

    for folder_name in folders_to_check:
        folder_path = PROJECT_ROOT / folder_name
        
        if folder_path.exists() and folder_path.is_dir():
            found_any = True
            print(f"📁 DOSSIER TROUVÉ : {folder_name}/")
            
            # Chercher tous les PDFs récursivement
            pdfs = list(folder_path.rglob("*.pdf"))
            print(f"   -> Contient {len(pdfs)} fichier(s) PDF.")
            
            if pdfs:
                print("   -> Arborescence des PDF :")
                for pdf in pdfs:
                    rel = pdf.relative_to(PROJECT_ROOT)
                    try:
                        size = pdf.stat().st_size / 1024
                        print(f"      * {rel} ({size:.1f} KB)")
                    except OSError:
                        print(f"      * {rel} (erreur de lecture)")
            print()

    if not found_any:
        print("❌ AUCUN dossier de données trouvé.")
        print("Vérifie que tu lances bien ce script depuis la racine du projet.")

    print("=" * 60)
    print(" FIN DE L'INSPECTION")
    print("=" * 60)

if __name__ == "__main__":
    inspect_project_data()