import json
import matplotlib.pyplot as plt
import os

# 1. Daftar model dan file JSON-nya
files = {
    'U-Net': '5S/UNet_history.json',
    'ResU-Net': '5S/ResUNet_history.json',
    'Attention U-Net': '5S/AttentionUNet_history.json',
    'Attention ResU-Net': '5S/AttentionResUNet_history.json'
}

# 2. Setup Dua Kanvas Plot Terpisah (Grid 2x2 masing-masing)
# Figure 1 khusus untuk Loss
fig_loss, axes_loss = plt.subplots(2, 2, figsize=(14, 10))
axes_loss = axes_loss.flatten()

# Figure 2 khusus untuk L-DSC
fig_dsc, axes_dsc = plt.subplots(2, 2, figsize=(14, 10))
axes_dsc = axes_dsc.flatten()

# 3. Iterasi setiap model untuk di-plot ke dua kanvas
for idx, (model_name, filename) in enumerate(files.items()):
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            data = json.load(f)
        
        # Sumbu X (Epoch dimulai dari 1)
        epochs = range(1, len(data['train_loss']) + 1)
        
        # ==========================================
        # PLOT 1: KHUSUS UNTUK LOSS (Train & Val)
        # ==========================================
        ax_loss = axes_loss[idx]
        ax_loss.plot(epochs, data['train_loss'], label='Train Loss', color='#1f77b4', linewidth=2.5)
        ax_loss.plot(epochs, data['val_loss'], label='Val Loss', color='#ff7f0e', linestyle='--', linewidth=2.5)
        
        ax_loss.set_xlabel('Epoch', fontsize=11)
        ax_loss.set_ylabel('Loss (Compound)', color='black', fontsize=11)
        
        # SET RENTANG Y-AXIS 0.0 HINGGA 1.0
        ax_loss.set_ylim(0.0, 1.0)
        
        ax_loss.set_title(f'{model_name} - Loss (3 Slices)', fontsize=14, fontweight='bold', pad=15)
        ax_loss.grid(True, linestyle=':', alpha=0.7)
        ax_loss.legend(loc='upper right', fontsize=10)
        
        # ==========================================
        # PLOT 2: KHUSUS UNTUK L-DSC (Val)
        # ==========================================
        ax_dsc = axes_dsc[idx]
        ax_dsc.plot(epochs, data['val_dsc_avg'], label='Val L-DSC', color='#2ca02c', linewidth=2.5, marker='o', markersize=5)
        
        ax_dsc.set_xlabel('Epoch', fontsize=11)
        ax_dsc.set_ylabel('L-DSC Score', color='#2ca02c', fontsize=11)
        
        # SET RENTANG Y-AXIS 0.0 HINGGA 1.0
        ax_dsc.set_ylim(0.0, 1.0)
        
        ax_dsc.set_title(f'{model_name} - L-DSC (3 Slices)', fontsize=14, fontweight='bold', pad=15)
        ax_dsc.grid(True, linestyle=':', alpha=0.7)
        ax_dsc.legend(loc='lower right', fontsize=10)
        
    else:
        axes_loss[idx].set_title(f'{model_name} - Data Tidak Ditemukan')
        axes_dsc[idx].set_title(f'{model_name} - Data Tidak Ditemukan')

# 4. Merapikan dan Menyimpan Gambar Secara Terpisah
# Simpan Gambar Loss
fig_loss.tight_layout()
fig_loss.savefig('Kurva_Loss_5S.png', dpi=300, bbox_inches='tight')

# Simpan Gambar L-DSC
fig_dsc.tight_layout()
fig_dsc.savefig('Kurva_LDSC_5S.png', dpi=300, bbox_inches='tight')

print("✅ Selesai! Gambar berhasil dipisah dan disimpan sebagai 'Kurva_Loss_5S.png' dan 'Kurva_LDSC_5S.png'")

plt.show()