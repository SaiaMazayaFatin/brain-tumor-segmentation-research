import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Data Hasil Ekstraksi Log (Rata-rata 3 Pasien)
# ==========================================
models = ['U-Net', 'ResU-Net', 'Attention U-Net', 'Attention ResU-Net']

# Titik threshold optimal (voxel)
thresholds_3s = [425, 500, 450, 300]
thresholds_5s = [500, 125, 325, 0]

# ==========================================
# 2. Fungsi untuk Menambahkan Label Angka
# ==========================================
def add_value_labels(ax, spacing=5):
    for rect in ax.patches:
        y_value = rect.get_height()
        x_value = rect.get_x() + rect.get_width() / 2
        label = "{:.0f}".format(y_value)
        # Menangani khusus nilai 0 agar label tetap terlihat rapi di atas garis
        if y_value == 0:
            ax.annotate(label, (x_value, 0), xytext=(0, spacing), 
                        textcoords="offset points", ha='center', va='bottom', 
                        fontsize=11, fontweight='bold', color='#d62728')
        else:
            ax.annotate(label, (x_value, y_value), xytext=(0, spacing),          
                        textcoords="offset points", ha='center', va='bottom', 
                        fontsize=11, fontweight='bold', color='#333333')

# ==========================================
# 3. Setup dan Plotting Gambar 1 (3 Slices)
# ==========================================
fig1, ax1 = plt.subplots(figsize=(10, 6))
bars1 = ax1.bar(models, thresholds_3s, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'], width=0.6, edgecolor='black')

ax1.set_title('Ambang Batas Optimal CCA - Arsitektur 3 Slices', fontsize=14, fontweight='bold', pad=15)
ax1.set_ylabel('Ambang Batas Volume (Voxel)', fontsize=12)
ax1.set_ylim(0, 550) 
ax1.grid(axis='y', linestyle='--', alpha=0.7)
ax1.set_axisbelow(True) 

add_value_labels(ax1)

plt.tight_layout()
plt.savefig('BarChart_CCA_3S_Real.png', dpi=300, bbox_inches='tight')

# ==========================================
# 4. Setup dan Plotting Gambar 2 (5 Slices)
# ==========================================
fig2, ax2 = plt.subplots(figsize=(10, 6))
bars2 = ax2.bar(models, thresholds_5s, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'], width=0.6, edgecolor='black')

ax2.set_title('Ambang Batas Optimal CCA - Arsitektur 5 Slices', fontsize=14, fontweight='bold', pad=15)
ax2.set_ylabel('Ambang Batas Volume (Voxel)', fontsize=12)
ax2.set_ylim(0, 550)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
ax2.set_axisbelow(True)

add_value_labels(ax2)

plt.tight_layout()
plt.savefig('BarChart_CCA_5S_Real.png', dpi=300, bbox_inches='tight')

print("✅ Selesai! Gambar Bar Chart dengan data riil berhasil disimpan.")
plt.show()