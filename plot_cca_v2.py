import re
import matplotlib.pyplot as plt
from collections import defaultdict

# ==========================================
# 1. Fungsi Parsing Otomatis dari log.txt
# ==========================================
def extract_optimal_thresholds(log_file_path):
    # Struktur penyimpanan: data[slices][model][threshold] = [list_of_ldsc_from_patients]
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    current_slice = None
    current_model = None
    
    # Membaca file log.txt
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Deteksi Konfigurasi Slice
            if "MEMULAI PENCARIAN UNTUK ARSITEKTUR 3 SLICES" in line:
                current_slice = '3 Slices'
            elif "MEMULAI PENCARIAN UNTUK ARSITEKTUR 5 SLICES" in line:
                current_slice = '5 Slices'
                
            # Deteksi Nama Model
            model_match = re.search(r'🚀 Menguji Model: (.*?) \(', line)
            if model_match:
                current_model = model_match.group(1).strip()
                
            # Deteksi Threshold dan Nilai L-DSC
            thresh_match = re.search(r'> Threshold\s+(\d+)\s+Voxel', line)
            ldsc_match = re.search(r'Avg L-DSC:\s+([0-9\.]+)%', line)
            
            if thresh_match and ldsc_match and current_slice and current_model:
                threshold = int(thresh_match.group(1))
                ldsc = float(ldsc_match.group(1))
                data[current_slice][current_model][threshold].append(ldsc)
                
    # Menghitung rata-rata dan mencari nilai optimal
    optimal_thresholds = {'3 Slices': {}, '5 Slices': {}}
    
    for slice_type, models in data.items():
        for model, thresholds in models.items():
            max_avg_ldsc = -1
            best_thresh = 0
            
            # Urutkan threshold dari kecil ke besar untuk mencari puncak paling awal
            for thresh in sorted(thresholds.keys()):
                ldsc_list = thresholds[thresh]
                avg_ldsc = sum(ldsc_list) / len(ldsc_list)
                
                # Jika menemukan rata-rata L-DSC yang lebih besar, perbarui titik optimal
                if avg_ldsc > max_avg_ldsc:
                    max_avg_ldsc = avg_ldsc
                    best_thresh = thresh
                    
            optimal_thresholds[slice_type][model] = best_thresh
            
    return optimal_thresholds

# ==========================================
# 2. Proses Data dan Siapkan Variabel Plotting
# ==========================================
# Pastikan file log.txt berada di folder yang sama dengan script ini
file_log = 'log.txt' 
optimal_data = extract_optimal_thresholds(file_log)

models_order = ['U-Net', 'ResU-Net', 'Attention U-Net', 'Attention ResU-Net']

# Ekstrak data sesuai urutan model
thresholds_3s = [optimal_data['3 Slices'].get(m, 0) for m in models_order]
thresholds_5s = [optimal_data['5 Slices'].get(m, 0) for m in models_order]

print(f"Optimal 3 Slices: {dict(zip(models_order, thresholds_3s))}")
print(f"Optimal 5 Slices: {dict(zip(models_order, thresholds_5s))}")

# ==========================================
# 3. Fungsi untuk Menambahkan Label Angka
# ==========================================
def add_value_labels(ax, spacing=5):
    for rect in ax.patches:
        y_value = rect.get_height()
        x_value = rect.get_x() + rect.get_width() / 2
        label = "{:.0f}".format(y_value)
        
        # Penanganan khusus jika nilainya 0 agar teks tidak menabrak sumbu X
        if y_value == 0:
            ax.annotate(label, (x_value, 0), xytext=(0, spacing), 
                        textcoords="offset points", ha='center', va='bottom', 
                        fontsize=11, fontweight='bold', color='#d62728')
        else:
            ax.annotate(label, (x_value, y_value), xytext=(0, spacing),          
                        textcoords="offset points", ha='center', va='bottom', 
                        fontsize=11, fontweight='bold', color='#333333')

# ==========================================
# 4. Plotting Bar Chart 3 Slices & 5 Slices
# ==========================================
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# --- FIGURE 1: 3 Slices ---
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.bar(models_order, thresholds_3s, color=colors, width=0.6, edgecolor='black')
ax1.set_title('Ambang Batas Optimal CCA - Arsitektur 3 Slices', fontsize=14, fontweight='bold', pad=15)
ax1.set_ylabel('Ambang Batas Volume (Voxel)', fontsize=12)
ax1.set_ylim(0, 550) 
ax1.grid(axis='y', linestyle='--', alpha=0.7)
ax1.set_axisbelow(True) 
add_value_labels(ax1)
fig1.tight_layout()
fig1.savefig('BarChart_CCA_3S_Auto.png', dpi=300, bbox_inches='tight')

# --- FIGURE 2: 5 Slices ---
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.bar(models_order, thresholds_5s, color=colors, width=0.6, edgecolor='black')
ax2.set_title('Ambang Batas Optimal CCA - Arsitektur 5 Slices', fontsize=14, fontweight='bold', pad=15)
ax2.set_ylabel('Ambang Batas Volume (Voxel)', fontsize=12)
ax2.set_ylim(0, 550)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
ax2.set_axisbelow(True)
add_value_labels(ax2)
fig2.tight_layout()
fig2.savefig('BarChart_CCA_5S_Auto.png', dpi=300, bbox_inches='tight')

print("\n✅ Selesai! Log berhasil dibaca secara otomatis dan kedua Bar Chart telah disimpan.")
plt.show()