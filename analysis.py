import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# SETTINGS
# =========================
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12,6)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("Tesla Deaths - Deaths.csv")

# =========================
# CLEAN COLUMN NAMES (VERY IMPORTANT)
# =========================
# Remove extra spaces from ALL string values
df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
df.columns = df.columns.str.strip()

# Rename for easier use
df = df.rename(columns={
    'Deaths': 'Deaths',
    'Country': 'Country',
    'State': 'State',
    'Autopilot claimed': 'Autopilot_Claimed',
    'Verified Tesla Autopilot Deaths': 'Verified_Deaths'
})

# =========================
# DATA CLEANING
# =========================
df = df.dropna(subset=['Year'])
df['Year'] = df['Year'].astype(int)

# Remove incorrect year values
df = df[df['Year'] > 2010]
# Convert Deaths to integer (remove .0)
df['Deaths'] = pd.to_numeric(df['Deaths'], errors='coerce').fillna(0).astype(int)
# =========================
# 📊 TABLE 1: YEAR-WISE DEATHS
# =========================
yearly = df.groupby('Year')['Deaths'].sum().reset_index()
print("\nTable 1: Year-wise Deaths\n", yearly)

# =========================
# 📈 FIGURE 1: DEATH TREND
# =========================
sns.lineplot(data=yearly, x='Year', y='Deaths', marker='o')
plt.title('Trend of Tesla Autopilot Deaths Over Time')
plt.savefig("figure1_trend.png")
plt.show()

# =========================
# 📊 TABLE 2: COUNTRY-WISE DEATHS
# =========================
country_stats = df.groupby('Country')['Deaths'].sum().sort_values(ascending=False).reset_index()
print("\nTable 2: Country-wise Deaths\n", country_stats)

# =========================
# 📈 FIGURE 2: COUNTRY DISTRIBUTION
# =========================
sns.barplot(data=country_stats.head(10), x='Deaths', y='Country')
plt.title('Top Countries by Tesla Autopilot Deaths')
plt.savefig("figure2_country.png")
plt.show()

# =========================
# 📊 TABLE 3: US STATE ANALYSIS
# =========================
us_df = df[df['Country'] == 'USA']
state_stats = us_df.groupby('State')['Deaths'].sum().sort_values(ascending=False).reset_index()
print("\nTable 3: US State-wise Deaths\n", state_stats.head(10))

# =========================
# 📈 FIGURE 3: TOP STATES
# =========================
sns.barplot(data=state_stats.head(10), x='Deaths', y='State')
plt.title('Top 10 US States with Tesla Autopilot Deaths')
plt.savefig("figure3_states.png")
plt.show()

# =========================
# 📊 TABLE 4: ROAD USER ANALYSIS
# =========================
road_users = ['Tesla driver', 'Tesla occupant', 'Other vehicle', 'Cyclists/ Peds']

# Convert '-' to 0 and numbers to int
for col in road_users:
    df[col] = df[col].replace('-', 0)
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

road_user_stats = df[road_users].sum()
print("\nTable 4: Deaths by Road User Type\n", road_user_stats)

# =========================
# 📈 FIGURE 4: ROAD USER COMPARISON
# =========================
road_user_stats.plot(kind='bar')
plt.title('Fatalities by Road User Type')
plt.ylabel('Number of Deaths')
plt.savefig("figure4_road_users.png")
plt.show()

# =========================
# CLEAN AUTOPILOT COLUMNS
# =========================
df['Autopilot_Claimed'] = pd.to_numeric(df['Autopilot_Claimed'], errors='coerce').fillna(0).astype(int)
df['Verified_Deaths'] = pd.to_numeric(df['Verified_Deaths'], errors='coerce').fillna(0).astype(int)

# =========================
# 📊 TABLE 5: COMPARISON
# =========================
comparison = pd.DataFrame({
    'Type': ['Autopilot Claimed', 'Verified Deaths'],
    'Count': [
        df['Autopilot_Claimed'].sum(),
        df['Verified_Deaths'].sum()
    ]
})

print("\nTable 5: Autopilot Claimed vs Verified\n", comparison)

# =========================
# 📈 FIGURE 5: BAR GRAPH
# =========================
sns.barplot(data=comparison, x='Type', y='Count')

plt.title('Autopilot Claimed vs Verified Deaths')
plt.xlabel('')
plt.ylabel('Number of Cases')

plt.savefig("figure5_autopilot.png")
plt.show()

# =========================
# 📈 FIGURE 6: DISTRIBUTION OF DEATHS PER INCIDENT
# =========================
sns.histplot(df['Deaths'], bins=10, kde=True)
plt.title('Distribution of Deaths per Incident')
plt.savefig("figure6_distribution.png")
plt.show()

# =========================
# 📈 FIGURE 7: INCIDENTS PER YEAR
# =========================
incidents_per_year = df['Year'].value_counts().sort_index()

sns.lineplot(x=incidents_per_year.index, y=incidents_per_year.values, marker='o')
plt.title('Number of Incidents per Year')
plt.xlabel('Year')
plt.ylabel('Incidents')
plt.savefig("figure7_incidents.png")
plt.show()

# =========================
# 📈 FIGURE 8: CUMULATIVE DEATHS
# =========================
cumulative = yearly['Deaths'].cumsum()

plt.plot(yearly['Year'], cumulative, marker='o')
plt.title('Cumulative Tesla Autopilot Deaths')
plt.xlabel('Year')
plt.ylabel('Cumulative Deaths')
plt.savefig("figure8_cumulative.png")
plt.show()