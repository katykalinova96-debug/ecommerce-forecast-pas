from builtins import print
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

DB_PATH = Path("data/warehouse.db")
SCREENSHOTS_DIR = Path("report/screenshots")
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

print("Starting EDA...")

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql("SELECT * FROM mart_weekly_demand", conn)
conn.close()

df['week_start'] = pd.to_datetime(df['week_start'])

print(f"Loaded rows: {len(df)}")
print(f"Period: {df['week_start'].min().date()} - {df['week_start'].max().date()}")
print(f"Categories: {df['category'].nunique()}")

weekly_total = df.groupby('week_start')['order_quantity'].sum().reset_index()
plt.figure(figsize=(14, 6))
plt.plot(weekly_total['week_start'], weekly_total['order_quantity'], marker='o', markersize=4, linewidth=2, color='#2196F3')
plt.title('Total weekly demand')
plt.xlabel('Week')
plt.ylabel('Number of product items')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(SCREENSHOTS_DIR / '01_total_demand_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved 01_total_demand_trend.png")

category_total = df.groupby('category')['order_quantity'].sum().nlargest(10)
plt.figure(figsize=(14, 6))
plt.barh(category_total.index, category_total.values, color='#4CAF50')
plt.title('Top 10 categories by demand')
plt.xlabel('Number of product items')
plt.gca().invert_yaxis()
for i, v in enumerate(category_total.values):
    plt.text(v + 50, i, f'{v:,}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(SCREENSHOTS_DIR / '02_top10_categories.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved 02_top10_categories.png")

top_cats = df.groupby('category')['order_quantity'].sum().nlargest(15).index
df_top = df[df['category'].isin(top_cats)].copy()
pivot = df_top.pivot_table(values='order_quantity', index='category', columns='week_start', aggfunc='sum')
plt.figure(figsize=(16, 8))
sns.heatmap(pivot, cmap='YlOrRd', linewidths=0.5, cbar_kws={'label': 'Demand'})
plt.title('Demand heatmap: week x category (top 15)')
plt.xlabel('Week')
plt.ylabel('Category')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(SCREENSHOTS_DIR / '03_heatmap_seasonality.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved 03_heatmap_seasonality.png")

top_cats_box = df.groupby('category')['order_quantity'].sum().nlargest(8).index
df_box = df[df['category'].isin(top_cats_box)].copy()
plt.figure(figsize=(14, 7))
sns.boxplot(data=df_box, x='category', y='order_quantity', palette='Set2')
plt.title('Weekly demand distribution (top 8 categories)')
plt.xlabel('Category')
plt.ylabel('Number of product items')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(SCREENSHOTS_DIR / '04_boxplot_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved 04_boxplot_distribution.png")

df_weather = df.dropna(subset=['temperature_mean'])
plt.figure(figsize=(12, 6))
plt.scatter(df_weather['temperature_mean'], df_weather['order_quantity'], alpha=0.3, s=20, color='#FF9800')
plt.title('Demand vs Temperature')
plt.xlabel('Mean Temperature (C)')
plt.ylabel('Number of product items')
z = np.polyfit(df_weather['temperature_mean'], df_weather['order_quantity'], 1)
p = np.poly1d(z)
plt.plot(df_weather['temperature_mean'].sort_values(), p(df_weather['temperature_mean'].sort_values()), "r--", linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.0f}')
plt.legend()
plt.tight_layout()
plt.savefig(SCREENSHOTS_DIR / '05_weather_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved 05_weather_correlation.png")

print("EDA finished.")