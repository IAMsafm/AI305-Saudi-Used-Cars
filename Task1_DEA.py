"""AI305 Task 1: Data Exploration Analysis (original analysis)."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import normalized_mutual_info_score

BASE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
OUT = BASE / 'task1_outputs'
OUT.mkdir(exist_ok=True)
df = pd.read_csv(BASE / 'UsedCarsSA_Unclean_EN.csv')
NUM = ['Year', 'Engine_Size', 'Mileage', 'Price_num']
CAT = ['Make', 'Type', 'Origin', 'Color', 'Options', 'Fuel_Type', 'Gear_Type', 'Condition', 'Region', 'Negotiable']
DESCRIPTIONS = {
    'Link': 'Advertisement URL (identifier, not a predictive feature)',
    'Make': 'Car manufacturer', 'Type': 'Car model', 'Year': 'Manufacturing year',
    'Origin': 'Listed vehicle origin', 'Color': 'Exterior color',
    'Options': 'Equipment level', 'Engine_Size': 'Engine capacity in liters',
    'Fuel_Type': 'Fuel category', 'Gear_Type': 'Transmission category',
    'Condition': 'Vehicle condition', 'Mileage': 'Distance traveled in km',
    'Region': 'Advertisement region', 'Price': 'Listed price in SAR or Negotiable',
    'Negotiable': 'Whether the price is negotiable'
}

def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + '.png'), dpi=150, bbox_inches='tight')
    plt.close()

print('1. DATA STRUCTURE: Each row represents one used-car advertisement.')
print('Shape:', df.shape)
print(df.head().to_string(index=False))
df.info()
for col in df.columns:
    print(col, ':', DESCRIPTIONS[col])

print('\n2. DATA QUALITY')
print('Missing values:\n', df.isna().sum())
print('Missing percentages:\n', df.isna().mean().mul(100).round(2))
print('Exact duplicates:', df.duplicated().sum())
print('Duplicate links:', df['Link'].duplicated().sum())
# Remove only identical rows; do not discard distinct listings with identical features.
clean = df.drop_duplicates().copy()
# Keep the split fixed for downstream tasks, before any fitted transformation.
train, test = train_test_split(clean, test_size=0.20, random_state=42)
train.to_csv(OUT / 'train.csv', index=False)
test.to_csv(OUT / 'test.csv', index=False)
print('Train/test shapes:', train.shape, test.shape)
# Numeric parsing is deterministic, not a fitted transformation.
for frame in (df, train, test):
    frame['Price_num'] = pd.to_numeric(frame['Price'], errors='coerce')
print('Negotiable text:', df['Price'].eq('Negotiable').sum())
print('Zero prices:', df['Price_num'].eq(0).sum())
print('Other nonnumeric prices:', (df['Price_num'].isna() & df['Price'].ne('Negotiable')).sum())
print('Negative prices:', df['Price_num'].lt(0).sum())
print('Negative mileage:', df['Mileage'].lt(0).sum())
print('Nonpositive engine size:', df['Engine_Size'].le(0).sum())
print('Years outside 1886–2026:', (~df['Year'].between(1886, 2026)).sum())
print('Mileage above 1 million (review, not automatic deletion):', df['Mileage'].gt(1000000).sum())
print('Price/negotiable disagreement:', (df['Price'].eq('Negotiable') != df['Negotiable']).sum())
print('Numerical ranges:\n', df[NUM].agg(['min','max']))

# Use training data for exploratory feature comparisons and any learned bin boundaries.
print('\n3. DESCRIPTIVE STATISTICS (training data)')
print(train[NUM].describe().round(2).T)
print(train[CAT].astype('object').describe().T)
for col in NUM:
    s = train[col].dropna()
    print(f'{col}: mean={s.mean():.2f}, median={s.median():.2f}, std={s.std():.2f}. Mean/median differences can indicate skew; std describes spread.')
print('\n4. CATEGORICAL DISTRIBUTIONS')
for col in CAT:
    counts = train[col].value_counts(dropna=False)
    table = pd.DataFrame({'count': counts, 'percent': counts / len(train) * 100})
    table.to_csv(OUT / f'distribution_{col}.csv')
    print(f'\n{col}:\n{table.round(2).to_string()}')
    print(f'Largest group: {counts.index[0]} ({100*counts.iloc[0]/len(train):.1f}%).')
    if train[col].nunique() == 1:
        print('Constant feature: cannot distinguish cars.')
    plt.figure(figsize=(9, 4))
    counts.head(12).sort_values().plot.barh()
    plt.title(f'{col}: most frequent categories (up to 12)')
    plt.xlabel('Count')
    save_plot(f'distribution_{col}')

print('\n5. PRICE RELATIONSHIPS')
# Unknown, zero and negative prices excluded from price comparisons only.
valid = train.loc[train['Price_num'] > 0].copy()
corr = valid[NUM].corr()
print(corr.round(3))
for col in NUM[:-1]:
    r = corr.loc[col, 'Price_num']
    print(f'{col}: Pearson r={r:.3f}; direction: {"positive" if r>0 else "negative" if r<0 else "none"}. Association is not causation.')
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Numerical correlation')
save_plot('correlation')
for col in NUM[:-1]:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=valid, x=col, y='Price_num', alpha=.3)
    plt.yscale('log')
    plt.title(f'Price vs {col} (log price axis)')
    save_plot(f'price_{col}')
for col in CAT:
    groups = valid[col].astype('string').fillna('Missing')
    stats = valid.groupby(groups)['Price_num'].agg(['count', 'mean', 'median']).sort_values('median', ascending=False)
    stats.to_csv(OUT / f'price_by_{col}.csv')
    print(f'\nPrice by {col}:\n{stats.round(2).to_string()}')
    supported = stats[stats['count'] >= 10]
    if len(supported) > 1:
        print(f'Among groups with at least 10 listings, highest median: {supported.index[0]}; lowest: {supported.index[-1]}.')
    else:
        print('Not enough comparable groups with known positive prices.')
    plot_data = valid.assign(group=groups)
    top = groups.value_counts().head(12).index
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=plot_data[plot_data['group'].isin(top)], x='group', y='Price_num')
    plt.yscale('log')
    plt.xticks(rotation=45, ha='right')
    plt.title(f'Price by {col} (up to 12 groups; log price axis)')
    save_plot(f'price_by_{col}')

print('\n6. CATEGORICAL TARGET ANALYSIS')
# Normalized mutual information (NMI) compares category associations, 0 to 1.
# Numeric features are quantile-binned on training data only; missingness is a separate bin.
# This is exploratory association, not classifier accuracy or causal importance.
binned = pd.DataFrame(index=train.index)
for col in CAT:
    binned[col] = train[col].astype('string').fillna('Missing')
for col in NUM:
    s = train[col].copy()
    if col == 'Price_num':
        s = s.where(s > 0)
    binned[col] = pd.qcut(s, q=10, duplicates='drop').astype('string').fillna('Missing')
all_scores = {}
for target in CAT:
    subset = binned.loc[train[target].notna()]
    if subset[target].nunique() < 2:
        print(f'{target}: constant target; no classification distinction possible.')
        continue
    scores = {}
    for feature in binned.columns:
        if feature == target:
            continue
        scores[feature] = normalized_mutual_info_score(subset[target], subset[feature]) if subset[feature].nunique() > 1 else 0.0
    ranking = pd.Series(scores).sort_values(ascending=False)
    all_scores[target] = ranking
    print(f'\nTarget: {target}\n{ranking.round(4).to_string()}')
    print('Strongest exploratory association:', ranking.index[0])
    ranking.sort_values().plot.barh(figsize=(8, 5))
    plt.xlabel('Normalized mutual information')
    plt.title(f'Feature associations with {target}')
    save_plot(f'target_{target}')
    # Inspect category distinctions for the strongest predictor (full contingency table).
    table = pd.crosstab(subset[target], subset[ranking.index[0]], normalize='index')
    table.to_csv(OUT / f'target_{target}_cross_table.csv')
pd.DataFrame(all_scores).to_csv(OUT / 'categorical_associations.csv')
print('Caution: high-cardinality variables can inflate association scores.')
print('Price availability directly reveals Negotiable; do not use it to predict Negotiable.')
print('Link is excluded as an identifier. Condition is constant and can be excluded from modeling.')
print('No missing values were imputed and no encoders/scalers were fitted to test data.')
print('Outputs saved to:', OUT)
