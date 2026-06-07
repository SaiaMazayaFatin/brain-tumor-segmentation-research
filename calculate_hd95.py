import re
from collections import defaultdict

def parse_log_with_hd95(file_path):
    # Menyimpan DSC dan HD95
    metrics = defaultdict(lambda: {'G-DSC': [], 'L-DSC': [], 'G-HD95': [], 'L-HD95': []})
    curr_model = None
    temp_g_hd, temp_l_hd = [], []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"❌ File {file_path} tidak ditemukan!")
        return

    for line in lines:
        rank_match = re.search(r'Rank \d+: (.+)', line)
        if rank_match:
            if curr_model and temp_g_hd and temp_l_hd:
                metrics[curr_model]['G-HD95'].append(sum(temp_g_hd)/len(temp_g_hd))
                metrics[curr_model]['L-HD95'].append(sum(temp_l_hd)/len(temp_l_hd))
            curr_model = rank_match.group(1).strip()
            temp_g_hd, temp_l_hd = [], []
            continue
        
        if curr_model:
            if '[Rata-Rata]' in line:
                m = re.search(r'G-DSC: ([\d.]+)%.*L-DSC: ([\d.]+)%', line)
                if m:
                    metrics[curr_model]['G-DSC'].append(float(m.group(1)))
                    metrics[curr_model]['L-DSC'].append(float(m.group(2)))
            elif '>> Global' in line:
                m = re.search(r'HD95: ([\d.]+) mm', line)
                if m: temp_g_hd.append(float(m.group(1)))
            elif '>> Lesion-wise' in line:
                m = re.search(r'HD95: ([\d.]+) mm', line)
                if m: temp_l_hd.append(float(m.group(1)))
                
    if curr_model and temp_g_hd and temp_l_hd:
        metrics[curr_model]['G-HD95'].append(sum(temp_g_hd)/len(temp_g_hd))
        metrics[curr_model]['L-HD95'].append(sum(temp_l_hd)/len(temp_l_hd))

    print("="*70)
    print(f"📊 REKAPITULASI TOTAL DSC & HD95 DARI: {file_path}")
    print("="*70)
    
    sorted_models = sorted(metrics.items(), key=lambda x: sum(x[1]['L-DSC'])/len(x[1]['L-DSC']), reverse=True)
    
    for rank, (model, m_data) in enumerate(sorted_models, 1):
        if not m_data['G-DSC']: continue
        a_gdsc = sum(m_data['G-DSC']) / len(m_data['G-DSC'])
        a_ldsc = sum(m_data['L-DSC']) / len(m_data['L-DSC'])
        a_ghd = sum(m_data['G-HD95']) / len(m_data['G-HD95'])
        a_lhd = sum(m_data['L-HD95']) / len(m_data['L-HD95'])
        
        print(f"Rank {rank}: {model}")
        print(f"   => DSC  | Global: {a_gdsc:.2f}%  | Lesion-wise: {a_ldsc:.2f}%")
        print(f"   => HD95 | Global: {a_ghd:.2f} mm | Lesion-wise: {a_lhd:.2f} mm\n")

if __name__ == "__main__":
    parse_log_with_hd95("info_3slices.txt")
    parse_log_with_hd95("info_5slices.txt")