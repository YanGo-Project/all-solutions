import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Загрузка данных
files = {
    'Baseline': '../csv/baseline.csv',
    'Iskander': '../csv/iskander.csv',
}

# ================================================================================================== #
# ЗАГРУЗКА ДАННЫХ С УНИФИКАЦИЕЙ КОЛОНОК
# ================================================================================================== #

data = {}
for name, file in files.items():
    df = pd.read_csv(file)
    
    # Унифицируем название колонки индекса
    if 'file' in df.columns and 'file_name' not in df.columns:
        df = df.rename(columns={'file': 'file_name'})
    
    data[name] = df.set_index('file_name')

baseline = data['Baseline']
metrics = ['score', 'time', 'distance']

# Определяем, для каких метрик "больше = лучше", а для каких "меньше = лучше"
metric_direction = {
    'score': 'higher',      # Больше score = лучше
    'time': 'lower',        # Меньше time = лучше
    'distance': 'lower'     # Меньше distance = лучше
}

# ================================================================================================== #
# ФИЛЬТРАЦИЯ ПО LIMIT (если колонка существует)
# ================================================================================================== #

# Все тесты (для отображения на оси X)
all_tests = sorted(baseline.index.tolist(), key=lambda x: int(x.replace('.json', '')))
all_x = [int(tc.replace('.json', '')) for tc in all_tests]

# Проверяем наличие колонки limit
limit_column = None
if 'limit' in baseline.columns:
    limit_column = 'limit'
elif 'time_limit' in baseline.columns:
    limit_column = 'time_limit'

if limit_column is not None:
    valid_mask = baseline['time'] <= baseline[limit_column]
    valid_tests = baseline[valid_mask].index.tolist()
    invalid_tests = baseline[~valid_mask].index.tolist()
    
    valid_nums = sorted([int(t.replace('.json', '')) for t in valid_tests])
    invalid_nums = sorted([int(t.replace('.json', '')) for t in invalid_tests])
    
    print("=" * 60)
    print(f"🔍 Найдена колонка '{limit_column}' - применяем фильтрацию")
    print(f"✅ Валидных тестов (time ≤ {limit_column}): {len(valid_tests)}")
    print(f"❌ Невалидных тестов (time > {limit_column}): {len(invalid_tests)}")
    print(f"\nВалидные: {valid_nums}")
    print(f"Невалидные: {invalid_nums}")
    print("=" * 60)
    print()
    
    test_cases_to_use = valid_tests
else:
    print("ℹ️  Колонка 'limit' не найдена - используем все тесты")
    test_cases_to_use = baseline.index.tolist()
    invalid_nums = []

test_cases = sorted(test_cases_to_use, key=lambda x: int(x.replace('.json', '')))

# ================================================================================================== #
# НАСТРОЙКА ЦВЕТОВ
# ================================================================================================== #

colors_map = {}
cmap = plt.cm.Set2
for idx, name in enumerate(files.keys()):
    if name == 'Baseline':
        colors_map[name] = 'black'
    else:
        colors_map[name] = cmap(idx - 1)

candidates = [name for name in files.keys() if name != 'Baseline']

# ================================================================================================== #
# ФУНКЦИЯ ДЛЯ НАСТРОЙКИ ОСИ X С ПОДПИСЯМИ
# ================================================================================================== #

def setup_x_axis_with_labels(ax, all_x, invalid_nums):
    """Настраивает ось X с подписями всех тестов, выделяя невалидные"""
    ax.set_xticks(all_x)
    
    # Создаём подписи: невалидные выделяем
    labels = []
    for num in all_x:
        if num in invalid_nums:
            labels.append(f'{num}*')  # Помечаем звёздочкой
        else:
            labels.append(str(num))
    
    ax.set_xticklabels(labels, fontsize=9)
    
    # Выделяем невалидные тесты красным цветом
    for i, label in enumerate(ax.get_xticklabels()):
        if all_x[i] in invalid_nums:
            label.set_color('red')
            label.set_fontweight('bold')

# ================================================================================================== #
# 1. ЛИНЕЙНЫЕ ГРАФИКИ АБСОЛЮТНЫХ ЗНАЧЕНИЙ
# ================================================================================================== #

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
title_suffix = f" (валидных: {len(test_cases)}, невалидных: {len(invalid_nums)})" if limit_column else ""
fig.suptitle(f'Сравнение метрик по тестам{title_suffix}', fontsize=16, fontweight='bold')

for idx, metric in enumerate(metrics):
    ax = axes[idx]
    
    for name, df in data.items():
        # Используем только отфильтрованные тесты
        x = sorted([int(tc.replace('.json', '')) for tc in test_cases if tc in df.index])
        y = [df.loc[f'{i}.json', metric] for i in x]
        
        avg = np.mean(y)
        
        linewidth = 3 if name == 'Baseline' else 2
        alpha = 0.7 if name == 'Baseline' else 1.0
        
        ax.plot(x, y, marker='o', color=colors_map[name], 
                linewidth=linewidth, alpha=alpha, markersize=6,
                label=f'{name} (avg:{avg:.0f})')
    if limit_column is not None:
        ax.set_xlabel('Test Case (* = невалидный)', fontweight='bold')
    ax.set_ylabel(metric.capitalize(), fontweight='bold')
    ax.set_title(f'{metric.upper()}', fontsize=12, fontweight='bold')
    ax.legend(framealpha=0.9, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Настраиваем ось X с подписями
    setup_x_axis_with_labels(ax, all_x, invalid_nums)

plt.tight_layout()
plt.savefig('comparison_lines_stats.png', dpi=300, bbox_inches='tight')
plt.show()

# ================================================================================================== #
# 2. ПРОЦЕНТНАЯ РАЗНИЦА - ЛИНИИ (ВСЕ ВМЕСТЕ)
# ================================================================================================== #

x = [int(tc.replace('.json', '')) for tc in test_cases]

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle(f'Процентная разница относительно Baseline{title_suffix}', fontsize=16, fontweight='bold')

for idx, metric in enumerate(metrics):
    ax = axes[idx]
    
    for name in candidates:
        df = data[name]
        percent = []
        x_filtered = []
        
        for tc in test_cases:
            if tc in df.index and tc in baseline.index:
                base_val = baseline.loc[tc, metric]
                if base_val != 0:
                    percent.append((df.loc[tc, metric] - base_val) / base_val * 100)
                    x_filtered.append(int(tc.replace('.json', '')))
        
        if percent:
            avg = np.mean(percent)
            min_val = np.min(percent)
            max_val = np.max(percent)
            
            ax.plot(x_filtered, percent, marker='o', color=colors_map[name], 
                    linewidth=2.5, markersize=7,
                    label=f'{name} (avg:{avg:+.1f}%, min:{min_val:+.1f}%, max:{max_val:+.1f}%)')
    if limit_column is not None:
        ax.set_xlabel('Test Case (* = невалидный)', fontweight='bold')
    ax.set_ylabel(f'Δ {metric.capitalize()} (%)', fontweight='bold')
    ax.set_title(f'{metric.upper()}', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.2, alpha=0.5)
    ax.legend(framealpha=0.9, loc='best', fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # Настраиваем ось X с подписями
    setup_x_axis_with_labels(ax, all_x, invalid_nums)

plt.tight_layout()
plt.savefig('percent_lines_stats.png', dpi=300, bbox_inches='tight')
plt.show()

# ================================================================================================== #
# 3. ПРОЦЕНТНАЯ РАЗНИЦА - КАЖДАЯ МЕТРИКА ОТДЕЛЬНО
# ================================================================================================== #

for metric in metrics:
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for name in candidates:
        df = data[name]
        percent = []
        x_filtered = []
        
        for tc in test_cases:
            if tc in df.index and tc in baseline.index:
                base_val = baseline.loc[tc, metric]
                if base_val != 0:
                    percent.append((df.loc[tc, metric] - base_val) / base_val * 100)
                    x_filtered.append(int(tc.replace('.json', '')))
        
        if percent:
            avg = np.mean(percent)
            min_val = np.min(percent)
            max_val = np.max(percent)
            
            ax.plot(x_filtered, percent, marker='o', color=colors_map[name], 
                    linewidth=3, markersize=8, markeredgewidth=1, markeredgecolor='white',
                    label=f'{name} (avg:{avg:+.1f}%, min:{min_val:+.1f}%, max:{max_val:+.1f}%)')
    
    if limit_column is not None:
        ax.set_xlabel('Test Case (* = невалидный)', fontweight='bold', fontsize=13)
    ax.set_ylabel(f'Δ {metric.capitalize()} (%)', fontweight='bold', fontsize=13)
    ax.set_title(f'Процентная разница: {metric.upper()}{title_suffix}', fontsize=16, fontweight='bold', pad=20)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.6)
    ax.legend(fontsize=10, loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3)
    
    # Настраиваем ось X с подписями
    setup_x_axis_with_labels(ax, all_x, invalid_nums)
    
    # Добавляем текст с перечислением невалидных тестов
    if invalid_nums:
        invalid_text = f"Невалидные: {', '.join(map(str, invalid_nums))}"
        ax.annotate(invalid_text, xy=(0.02, 0.02), xycoords='axes fraction',
                    fontsize=9, color='red', style='italic',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'percent_line_stats_{metric}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Сохранено: percent_line_stats_{metric}.png')

# ================================================================================================== #
# 4. СТОЛБЧАТЫЕ ДИАГРАММЫ АБСОЛЮТНОЙ РАЗНИЦЫ
# ================================================================================================== #

# Используем ВСЕ тесты для оси X
x_pos = np.arange(len(all_tests))
width = 0.8 / len(candidates)

for metric in metrics:
    fig, ax = plt.subplots(figsize=(14, 7))
    
    bar_idx = 0
    for name in candidates:
        df = data[name]
        diff = []
        
        # Проходим по ВСЕМ тестам
        for tc in all_tests:
            tc_num = int(tc.replace('.json', ''))
            
            if tc_num in invalid_nums:
                # Невалидный тест - ставим 0 (или np.nan чтобы не рисовать)
                diff.append(0)
            elif tc in df.index and tc in baseline.index:
                diff.append(df.loc[tc, metric] - baseline.loc[tc, metric])
            else:
                diff.append(0)
        
        # Статистика только по валидным тестам
        valid_diffs = [d for i, d in enumerate(diff) if all_x[i] not in invalid_nums]
        avg = np.mean(valid_diffs)
        min_val = np.min(valid_diffs)
        max_val = np.max(valid_diffs)
        
        ax.bar(x_pos + bar_idx * width, diff, width, 
               alpha=0.8, color=colors_map[name],
               label=f'{name} (avg:{avg:+.0f}, min:{min_val:+.0f}, max:{max_val:+.0f})')
        
        bar_idx += 1

    if limit_column is not None:
        ax.set_xlabel('Test Case (* = невалидный)', fontweight='bold', fontsize=12)
    ax.set_ylabel(f'Δ {metric.capitalize()}', fontweight='bold', fontsize=12)
    ax.set_title(f'Абсолютная разница: {metric.upper()}{title_suffix}', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos + width * (len(candidates) - 1) / 2)
    
    # Создаём подписи с пометкой невалидных
    labels = []
    for tc in all_tests:
        tc_num = int(tc.replace('.json', ''))
        if tc_num in invalid_nums:
            labels.append(f'{tc_num}*')
        else:
            labels.append(str(tc_num))
    
    ax.set_xticklabels(labels, rotation=45, ha='right')
    
    # Выделяем невалидные тесты красным цветом
    for i, label in enumerate(ax.get_xticklabels()):
        if all_x[i] in invalid_nums:
            label.set_color('red')
            label.set_fontweight('bold')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Добавляем текст с перечислением невалидных тестов
    if invalid_nums:
        invalid_text = f"Невалидные: {', '.join(map(str, invalid_nums))}"
        ax.annotate(invalid_text, xy=(0.02, 0.98), xycoords='axes fraction',
                    fontsize=9, color='red', style='italic', va='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'absolute_diff_bar_stats_{metric}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✅ Сохранено: absolute_diff_bar_stats_{metric}.png')


# ================================================================================================== #
# СВОДНАЯ СТАТИСТИКА
# ================================================================================================== #

print("\n" + "=" * 70)
print("📊 СВОДНАЯ СТАТИСТИКА")
print("=" * 70)
print(f"Использовано тестов: {len(test_cases)}")
if invalid_nums:
    print(f"Невалидные тесты (пропущены): {invalid_nums}")

for name in candidates:
    df = data[name]
    print(f"\n{'─' * 70}")
    print(f"📈 {name} vs Baseline")
    print(f"{'─' * 70}")
    
    for metric in metrics:
        diffs = []
        percents = []
        wins = 0
        losses = 0
        ties = 0
        
        direction = metric_direction.get(metric, 'higher')
        
        for tc in test_cases:
            if tc in df.index and tc in baseline.index:
                base_val = baseline.loc[tc, metric]
                cand_val = df.loc[tc, metric]
                diffs.append(cand_val - base_val)
                
                if base_val != 0:
                    percents.append((cand_val - base_val) / base_val * 100)
                
                # Подсчёт побед/поражений/ничьих
                if direction == 'higher':
                    # Больше = лучше (например, score)
                    if cand_val > base_val:
                        wins += 1
                    elif cand_val < base_val:
                        losses += 1
                    else:
                        ties += 1
                else:
                    # Меньше = лучше (например, time, distance)
                    if cand_val < base_val:
                        wins += 1
                    elif cand_val > base_val:
                        losses += 1
                    else:
                        ties += 1
        
        if diffs:
            total = wins + losses + ties
            win_rate = (wins / total * 100) if total > 0 else 0
            
            better_symbol = "↑" if direction == 'higher' else "↓"
            
            print(f"  {metric.upper():10} | Δabs: {np.mean(diffs):+8.1f} (avg) | Δ%: {np.mean(percents):+6.1f}% (avg)")
            print(f"             | 🏆 Побед: {wins:3}/{total} ({win_rate:5.1f}%) | 💀 Поражений: {losses:3} | 🤝 Ничьих: {ties:3}  [{better_symbol} лучше]")

# ================================================================================================== #
# ДЕТАЛЬНАЯ ТАБЛИЦА ПОБЕД ПО МЕТРИКАМ
# ================================================================================================== #

print("\n" + "=" * 70)
print("🏆 ТАБЛИЦА ПОБЕД (по каждой метрике)")
print("=" * 70)

# Заголовок таблицы
header = f"{'Алгоритм':<15}"
for metric in metrics:
    direction = metric_direction.get(metric, 'higher')
    symbol = "↑" if direction == 'higher' else "↓"
    header += f" | {metric.upper():^20}"
print(header)
print("-" * len(header))

for name in candidates:
    df = data[name]
    row = f"{name:<15}"
    
    for metric in metrics:
        direction = metric_direction.get(metric, 'higher')
        wins = 0
        total = 0
        
        for tc in test_cases:
            if tc in df.index and tc in baseline.index:
                base_val = baseline.loc[tc, metric]
                cand_val = df.loc[tc, metric]
                total += 1
                
                if direction == 'higher':
                    if cand_val > base_val:
                        wins += 1
                else:
                    if cand_val < base_val:
                        wins += 1
        
        win_rate = (wins / total * 100) if total > 0 else 0
        row += f" | {wins:3}/{total:3} ({win_rate:5.1f}%)    "
    
    print(row)

# ================================================================================================== #
# ОБЩИЙ СЧЁТ (СУММА ПОБЕД ПО ВСЕМ МЕТРИКАМ)
# ================================================================================================== #

print("\n" + "=" * 70)
print("🎯 ОБЩИЙ СЧЁТ (сумма побед по всем метрикам)")
print("=" * 70)

for name in candidates:
    df = data[name]
    total_wins = 0
    total_losses = 0
    total_ties = 0
    total_comparisons = 0
    
    for metric in metrics:
        direction = metric_direction.get(metric, 'higher')
        
        for tc in test_cases:
            if tc in df.index and tc in baseline.index:
                base_val = baseline.loc[tc, metric]
                cand_val = df.loc[tc, metric]
                total_comparisons += 1
                
                if direction == 'higher':
                    if cand_val > base_val:
                        total_wins += 1
                    elif cand_val < base_val:
                        total_losses += 1
                    else:
                        total_ties += 1
                else:
                    if cand_val < base_val:
                        total_wins += 1
                    elif cand_val > base_val:
                        total_losses += 1
                    else:
                        total_ties += 1
    
    win_rate = (total_wins / total_comparisons * 100) if total_comparisons > 0 else 0
    
    print(f"\n{name}:")
    print(f"  🏆 Всего побед:     {total_wins:4} / {total_comparisons} ({win_rate:.1f}%)")
    print(f"  💀 Всего поражений: {total_losses:4} / {total_comparisons} ({total_losses/total_comparisons*100:.1f}%)")
    print(f"  🤝 Всего ничьих:    {total_ties:4} / {total_comparisons} ({total_ties/total_comparisons*100:.1f}%)")

print("\n" + "=" * 70)
print("ℹ️  Примечание:")
print("   ↑ = больше лучше (score)")
print("   ↓ = меньше лучше (time, distance)")
print("=" * 70)
