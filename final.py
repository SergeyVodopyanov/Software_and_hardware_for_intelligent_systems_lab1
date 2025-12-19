import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

files = [
    'TOP500_202406.xlsx',
    'TOP500_202411.xlsx',
    'TOP500_202506.xlsx'
]

period_names = ['2024-06', '2024-11', '2025-06']
all_data = []
stats_results = []
period_data = {}

for idx, (file_name, period) in enumerate(zip(files, period_names)):
    try:
        df = pd.read_excel(file_name)
        hpcg_series = df['HPCG [TFlop/s]'].dropna()
        hpcg_clean = hpcg_series.astype(str).str.replace(' ', '').str.replace(',', '.').astype(float)
        
        hpcg_mflops = hpcg_clean * 1_000_000
        
        all_data.append(hpcg_mflops)
        period_data[period] = hpcg_mflops
        
        stats = {
            'period': period,
            'count': len(hpcg_mflops),
            'mean': hpcg_mflops.mean(),
            'median': np.median(hpcg_mflops),
            'std': hpcg_mflops.std(),
            'min': hpcg_mflops.min(),
            'max': hpcg_mflops.max(),
            'q1': np.percentile(hpcg_mflops, 25),
            'q3': np.percentile(hpcg_mflops, 75)
        }
        stats_results.append(stats)
        
    except FileNotFoundError:
        print(f"Файл {file_name} не найден")
    except KeyError:
        print(f"В файле {file_name} нет столбца HPCG [TFlop/s]")

if len(all_data) > 0:
    combined_data = pd.concat(all_data, ignore_index=True)
    
    total_stats = {
        'period': 'Все периоды',
        'count': len(combined_data),
        'mean': combined_data.mean(),
        'median': np.median(combined_data),
        'std': combined_data.std(),
        'min': combined_data.min(),
        'max': combined_data.max(),
        'q1': np.percentile(combined_data, 25),
        'q3': np.percentile(combined_data, 75)
    }
    stats_results.append(total_stats)
    
    stats_df = pd.DataFrame(stats_results)
    
    colors = ['blue', 'green', 'red', 'purple']
    
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 2, 1)
    periods = stats_df['period'].tolist()[:-1]
    means = stats_df['mean'].tolist()[:-1]
    medians = stats_df['median'].tolist()[:-1]
    
    x_pos = np.arange(len(periods))
    width = 0.35
    
    plt.bar(x_pos - width/2, [m/1e9 for m in means], width, label='Среднее', color='skyblue', alpha=0.8)
    plt.bar(x_pos + width/2, [m/1e9 for m in medians], width, label='Медиана', color='orange', alpha=0.8)
    
    plt.xlabel('Период', fontsize=11)
    plt.ylabel('HPCG (GFLOPS)', fontsize=11)
    plt.title('Динамика среднего и медианы HPCG', fontsize=13, fontweight='bold')
    plt.xticks(x_pos, periods)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    q1_values = stats_df['q1'].tolist()[:-1]
    q3_values = stats_df['q3'].tolist()[:-1]
    
    plt.plot(periods, [q/1e9 for q in q1_values], 'o-', linewidth=2, markersize=8, label='Q1 (25%)', color='green')
    plt.plot(periods, [q/1e9 for q in q3_values], 's-', linewidth=2, markersize=8, label='Q3 (75%)', color='red')
    
    plt.xlabel('Период', fontsize=11)
    plt.ylabel('HPCG (GFLOPS)', fontsize=11)
    plt.title('Динамика квартилей HPCG', fontsize=13, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    min_values = stats_df['min'].tolist()[:-1]
    max_values = stats_df['max'].tolist()[:-1]
    
    plt.plot(periods, [m/1e9 for m in min_values], 'o-', linewidth=2, markersize=8, label='Минимум', color='blue')
    plt.plot(periods, [m/1e9 for m in max_values], 's-', linewidth=2, markersize=8, label='Максимум', color='red')
    
    plt.xlabel('Период', fontsize=11)
    plt.ylabel('HPCG (GFLOPS)', fontsize=11)
    plt.title('Динамика минимума и максимума HPCG', fontsize=13, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    std_values = stats_df['std'].tolist()[:-1]
    
    plt.bar(periods, [s/1e9 for s in std_values], color='purple', alpha=0.7)
    
    plt.xlabel('Период', fontsize=11)
    plt.ylabel('Стандартное отклонение (GFLOPS)', fontsize=11)
    plt.title('Динамика стандартного отклонения HPCG', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hpcg_trends_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("График анализа трендов HPCG сохранен в файл 'hpcg_trends_analysis.png'")
    
    plt.figure(figsize=(12, 8))
    
    colors_kde = ['blue', 'green', 'red']
    colors_hist = ['lightblue', 'lightgreen', 'lightcoral']
    
    for idx, period in enumerate(period_names):
        if period in period_data:
            data = period_data[period]
            n_bins = 30
            
            counts, bins = np.histogram(data, bins=n_bins)
            bin_centers = (bins[:-1] + bins[1:]) / 2
            normalized_counts = counts / (len(data) * (bins[1] - bins[0]))
            
            plt.bar(bin_centers, normalized_counts, width=(bins[1]-bins[0])*0.8, 
                   alpha=0.3, label=f'{period} гистограмма ({len(data)} систем)', 
                   color=colors_hist[idx])
            
            kde = gaussian_kde(data)
            x_kde = np.linspace(data.min(), data.max(), 1000)
            y_kde = kde(x_kde)
            plt.plot(x_kde, y_kde, linewidth=2, label=f'{period} KDE', color=colors_kde[idx])
    
    plt.xlabel('HPCG (MFLOPS)', fontsize=12)
    plt.ylabel('Количество систем (гистограмма) / Нормализованная плотность (KDE)', fontsize=11)
    plt.title('Распределение систем по производительности HPCG с KDE', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ticklabel_format(axis='x', style='sci', scilimits=(6,6))
    
    plt.tight_layout()
    plt.savefig('hpcg_combined_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("График совмещённого распределения HPCG сохранен в файл 'hpcg_combined_distribution.png'")
    
    print("="*80)
    print("АНАЛИЗ ДИНАМИКИ HPCG")
    print("="*80)
    
    for i in range(1, len(period_names)):
        current_period = period_names[i]
        prev_period = period_names[0]
        
        current_stats = stats_results[i]
        prev_stats = stats_results[0]
        
        mean_change = ((current_stats['mean'] - prev_stats['mean']) / prev_stats['mean']) * 100
        median_change = ((current_stats['median'] - prev_stats['median']) / prev_stats['median']) * 100
        max_change = ((current_stats['max'] - prev_stats['max']) / prev_stats['max']) * 100
        
        print(f"{current_period} по сравнению с {prev_period}:")
        print(f"  Среднее HPCG: {mean_change:+.1f}%")
        print(f"  Медиана HPCG: {median_change:+.1f}%")
        print(f"  Максимум HPCG: {max_change:+.1f}%")
        print()
    
    print("ТАБЛИЦА СТАТИСТИК HPCG (TFLOPS)")
    print("="*90)
    print(f"{'Период':<12} {'Кол-во':>8} {'Среднее':>12} {'Медиана':>12} {'Мин':>12} {'Макс':>12} {'Q1':>12} {'Q3':>12} {'Std':>12}")
    print("-"*90)
    
    for _, row in stats_df.iterrows():
        print(f"{row['period']:<12} {int(row['count']):>8} {row['mean']/1e6:>12.3f} {row['median']/1e6:>12.3f} "
              f"{row['min']/1e6:>12.3f} {row['max']/1e6:>12.3f} "
              f"{row['q1']/1e6:>12.3f} {row['q3']/1e6:>12.3f} {row['std']/1e6:>12.3f}")
    
    print("="*90)