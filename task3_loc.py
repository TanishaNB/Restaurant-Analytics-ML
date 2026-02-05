import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster
#loading dataset
print("Cleaning data...")
df = pd.read_csv('Dataset .csv')
#cleaning
df = df.dropna(subset=['Latitude', 'Longitude', 'City', 'Aggregate rating'])
#calculate based on cities
print("\nCalculating Statistics by City...")
city_stats = df.groupby('City').agg({
    'Restaurant ID': 'count',
    'Aggregate rating': 'mean',
    'Price range': 'mean'
}).rename(columns={'Restaurant ID': 'Count', 'Aggregate rating': 'Avg_Rating', 'Price range': 'Avg_Price'})
#through concentration
city_stats = city_stats.sort_values(by='Count', ascending=False)
print("\nTop 10 Cities by Restaurant Concentration:")
print(city_stats.head(10))
#data visualization
plt.figure(figsize=(12, 6))
city_stats['Count'].head(15).plot(kind='bar', color='skyblue')
plt.title('Concentration of Restaurants by City (Top 15)')
plt.ylabel('Number of Restaurants')
plt.xlabel('City')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print("\nGenerating Map...")
df_sample = df.sample(min(1000, len(df)))
map_center = [df['Latitude'].mean(), df['Longitude'].mean()]
m = folium.Map(location=map_center, zoom_start=4)
marker_cluster = MarkerCluster().add_to(m)
for idx, row in df_sample.iterrows():
    folium.Marker(
        location=[row['Latitude'], row['Longitude']],
        popup=f"Name: {row['Restaurant Name']}<br>City: {row['City']}<br>Rating: {row['Aggregate rating']}",
    ).add_to(marker_cluster)
m.save('restaurant_map.html')
print("\n" + "="*40)
print("GEOGRAPHICAL INSIGHTS")
print("="*40)
top_city = city_stats.index[0]
print(f"- Insight 1: The highest concentration of restaurants is in {top_city} with {city_stats.iloc[0]['Count']} listings.")
best_rated_city = city_stats[city_stats['Count'] > 10].sort_values(by='Avg_Rating', ascending=False).index[0]
print(f"- Insight 2: Among major cities, {best_rated_city} has the highest average rating.")
price_corr = df['Price range'].corr(df['Aggregate rating'])
print(f"- Insight 3: The correlation between Price and Rating is {price_corr:.2f}.")
print("="*40)