import re
from collections import defaultdict

def parse_and_average_log(file_path):
    # Dictionary untuk menyimpan daftar skor setiap model
    model_metrics = defaultdict(lambda: {'G-DSC': [], 'L-DSC': []})
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"❌ File {file_path} tidak ditemukan!")
        return

    current_model = None
    
    for line in lines:
        # 1. Mencari baris yang berisi nama model (contoh: "Rank 1: U-Net")
        rank_match = re.search(r'Rank \d+: (.+)', line)
        if rank_match:
            current_model = rank_match.group(1).strip()
            continue
        
        # 2. Mencari baris skor di bawah nama model tersebut
        if current_model and '[Rata-Rata]' in line:
            metrics_match = re.search(r'G-DSC: ([\d.]+)%.*L-DSC: ([\d.]+)%', line)
            if metrics_match:
                g_dsc = float(metrics_match.group(1))
                l_dsc = float(metrics_match.group(2))
                model_metrics[current_model]['G-DSC'].append(g_dsc)
                model_metrics[current_model]['L-DSC'].append(l_dsc)
            current_model = None # Reset setelah skor ditemukan
            
    # 3. Menghitung dan mencetak hasil akhir
    print("="*60)
    print(f"📊 REKAPITULASI TOTAL DARI: {file_path}")
    print("="*60)
    
    # Mengurutkan model dari skor L-DSC tertinggi
    sorted_models = sorted(model_metrics.items(), key=lambda x: sum(x[1]['L-DSC'])/len(x[1]['L-DSC']), reverse=True)
    
    for rank, (model, metrics) in enumerate(sorted_models, 1):
        if not metrics['G-DSC']: continue
        
        avg_g = sum(metrics['G-DSC']) / len(metrics['G-DSC'])
        avg_l = sum(metrics['L-DSC']) / len(metrics['L-DSC'])
        count = len(metrics['G-DSC'])
        
        print(f"Rank {rank}: {model} (Dievaluasi pada {count} Pasien)")
        print(f"   => Rata-rata G-DSC : {avg_g:.2f}%")
        print(f"   => Rata-rata L-DSC : {avg_l:.2f}%\n")

if __name__ == "__main__":
    # Ganti dengan nama file log Maza yang sebenarnya
    parse_and_average_log("info_3slices.txt")
    
    # Jika Maza punya log 5 slices, bisa uncomment baris di bawah ini:
    parse_and_average_log("info_5slices.txt")