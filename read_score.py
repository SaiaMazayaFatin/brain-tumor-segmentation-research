import json
import os

def baca_skor_pasien(json_path, target_patients):
    print(f"\n🔍 Membaca file: {json_path}")
    if not os.path.exists(json_path):
        print(f"❌ File {json_path} tidak ditemukan!")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    for pat_id in target_patients:
        if pat_id not in data:
            print(f"\n⚠️ Pasien {pat_id} tidak ada di dalam JSON.")
            continue
            
        print(f"\n{'='*70}")
        print(f"📊 DATA SKOR PASIEN: {pat_id}")
        print(f"{'='*70}")
        
        pasien_data = data[pat_id]
        
        # Ekstrak dan print skor tiap model
        for m_name, metrik in pasien_data.items():
            avg_g_dsc = metrik['Avg_G_DSC'] * 100
            avg_l_dsc = metrik['Avg_L_DSC'] * 100
            
            # Ekstrak skor G-DSC dan G-HD95 untuk region spesifik
            wt_dsc = metrik['Regions']['WT']['G_DSC'] * 100
            wt_hd = metrik['Regions']['WT']['G_HD']
            
            tc_dsc = metrik['Regions']['TC']['G_DSC'] * 100
            tc_hd = metrik['Regions']['TC']['G_HD']
            
            et_dsc = metrik['Regions']['ET']['G_DSC'] * 100
            et_hd = metrik['Regions']['ET']['G_HD']
            
            print(f"🟢 {m_name}")
            print(f"   => Rata-Rata | G-DSC: {avg_g_dsc:.2f}% | L-DSC: {avg_l_dsc:.2f}%")
            print(f"   => Region WT | G-DSC: {wt_dsc:.2f}% | HD95: {wt_hd:.2f} mm")
            print(f"   => Region TC | G-DSC: {tc_dsc:.2f}% | HD95: {tc_hd:.2f} mm")
            print(f"   => Region ET | G-DSC: {et_dsc:.2f}% | HD95: {et_hd:.2f} mm\n")

if __name__ == "__main__":
    # Target pasien yang ingin kita bahas di naskah 3 Slices
    pasien_skripsi = [
        "BraTS-GLI-00005-101", # Best Case
        "BraTS-GLI-00027-100",
        "BraTS-GLI-00033-100"  # Average Case
    ]
    
    baca_skor_pasien("output_3S/metrics_3S.json", pasien_skripsi)

    pasien_skripsi = [
        "BraTS-GLI-00005-101", # Best Case
        "BraTS-GLI-00005-100",
        "BraTS-GLI-00006-100"    # Average Case
    ]
    
    baca_skor_pasien("output_5S/metrics_5S.json", pasien_skripsi)