import ast #this will allow us to turn the string into python dicts because it interprets them how they look
import io
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import requests


#dropping the columns that are not needed
def drop_unused_cols(data):
    data = data.drop(columns=['url','image_url','Unnamed: 2','Unnamed: 40'])
    return data


#Converting the sqft_lot feature to sqft where it is currently in acres and also converting to numeric values
def clean_sqft_lot(data):
    #grab the column to use it for the transformation
    lot_sqft = data['sqft_lot'].copy().astype(str).str.lower()
    #now get all of the indices that currently use acres instead of sqft
    acres_mask = lot_sqft.str.contains('acre',na=False)
    #convert the column to numeric by stripping the unit label from it
    lot_num = pd.to_numeric(lot_sqft.str.replace(r'[^\d.]','',regex=True),errors='coerce')
    #some acre values are mislabeled as sqft (ex: "0.26 sqft" is really 0.26 acres), so small decimals get treated as acres too
    acres_mask = acres_mask | ((lot_num < 20) & (lot_num % 1 != 0))
    #now convert all acre units to sqft using the acres mask from above
    data['sqft_lot'] = np.where(acres_mask, lot_num*43560,lot_num)
    #anything still under 500 sqft (junk values like "13 sqft", "4 sqft") or over 1 billion (garbled entry) is impossible so mark as NaN
    data.loc[(data['sqft_lot'] < 500) | (data['sqft_lot'] > 1e9), 'sqft_lot'] = np.nan
    return data


#Now converting the sqft feature to numeric, just need to strip the ',' in each
def clean_sqft(data):
    sqft = data['sqft'].copy() #grabbing a copy of column
    data['sqft'] = pd.to_numeric(sqft.str.replace(',',''),errors='coerce')
    #99990/99999 are placeholder values and anything under 100 sqft is junk (ex: "1"), so mark as NaN so impute_sqft fills them later
    data.loc[(data['sqft'] < 100) | (data['sqft'] >= 99990) | (data['sqft'] == 9999), 'sqft'] = np.nan
    return data


#converting estimated monthly payment and price to numeric, then dropping estimated monthly payment because of leakage
def clean_payment_and_price(data):
    #converting estimated monthly payment to numeric by stripping the other stuff
    pym_clean = pd.to_numeric(data['estimated_monthly_payment'].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce')

    #doing the same for price
    price_clean = pd.to_numeric(data['price'].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce')

    #only overwrite if the conversion worked
    if pym_clean.notna().any():
        data['estimated_monthly_payment'] = pym_clean
    if price_clean.notna().any():
        data['price'] = price_clean

    #since they are correlated im going to save it for another possible target later on but drop from features because of leakage
    est_payments = data['estimated_monthly_payment']
    data = data.drop(columns=['estimated_monthly_payment'])
    return data


#Dropping houses with impossible prices (anything under $25k is a junk entry, not a real sale price). Price is the target so drop the rows instead of imputing
def drop_low_price(data):
    low_price = data['price'] < 25000
    print(low_price.sum(), 'rows dropped for price under $25k')
    data = data[~low_price]
    return data


#Setting property type to lower case so there are no duplicate values
def clean_property_type(data):
    prop_type = data['property_type']
    prop_type = prop_type.str.lower()
    data['property_type'] = prop_type
    return data


#Changing price per square foot feature to be numeric by stripping all non-numeric parts of each instance
def clean_price_per_sqft(data):
    data['price_per_sqft'] = pd.to_numeric(data['price_per_sqft'].astype(str).str.replace(r'[^\d.]','',regex=True),errors='coerce')
    return data


#making sure the year built is valid, non-valid values are marked as NaN
def clean_year_built(data):
    bad_date = (data['year_built']<1600) | (data['year_built']>2026)
    #mark as NaN
    data.loc[bad_date, 'year_built'] = np.nan
    return data


#Parking total spaces-- taking out the unrealistic values
#over 20 spaces is impossible for a single house/condo (condos were listing the whole complex's lot), but big multi family buildings can really have that many
def clean_parking_total_spaces(data):
    parking_totals = data['parking_total_spaces']
    too_many = (parking_totals > 20) & (data['property_type'] != 'multi family')
    data['parking_total_spaces'] = np.where(too_many | (parking_totals >= 99), np.nan, parking_totals)
    return data


#Walk score, bike score, transit score
def convert_score(df,col_name=['walk_score','transit_score','bike_score']):
    #go thru each feature for this category
    for col in col_name:
        og_col = df[col].copy()
        df[col] = pd.to_numeric(og_col.astype(str).str.split('/').str[0],errors='coerce')
        df[col] = (df[col] / 100)*100 #divide by 100 to get the true score
    return df

#Distance from each school-- convert to float first and then use log
def distance_convert(df,col_name=['high_school_distance','elementary_school_distance','middle_school_distance']):
    for col in col_name:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(r'[^\d.]','',regex=True),errors='coerce')
        #now log the distance
        df[col] = np.log1p(df[col])
    return df


#All of the natural disaster risks (flood, fire, wind, air, heat)
def convert_disaster_risk(df,col_name=['fire_risk','flood_risk','wind_risk','air_risk','heat_risk']):
    for col in col_name:
        #first grabbing stripping the strings to only the divide expression "1/10"
        df[col] = df[col].astype(str).str.replace(r'[^\d./]','',regex=True)
        #now convert to numeric by splitting at the "/" and only keeping the numerator (the first item in the list)
        #keeping only the numerator will give you the number between 0 and 10
        df[col] = pd.to_numeric(df[col].astype(str).str.split('/').str[0],errors='coerce')
    return df


#Parking uncovered spaces-- going to map yes to 1 and NaN to No
def clean_parking_uncovered_spaces(data):
    unc_spaces = data['parking_uncovered_spaces']
    data['parking_uncovered_spaces'] = np.where(unc_spaces=='yes',1,0)
    return data


#For parking garage spaces cap off the spots at 10
def clean_parking_garage_spaces(data):
    data['parking_garage_spaces'] = data['parking_garage_spaces'].clip(upper=10)
    return data


#Dropping the price per square foot because it is leakage
def drop_price_per_sqft(data):
    data = data.drop(columns='price_per_sqft')
    return data


#Creating the latitude and longtitude features using the US Census geocoding API
def geocode_addresses(data, use_cache=True):
    #remove unit text like "FLOOR 3" / "UNIT 2B" that causes no-matches
    addr = data['address'].str.replace(r'\s+(FLOOR|UNIT|APT|STE|#)\s*\S+', '', regex=True, case=False)

    #split "197 Lowell St, Arlington, MA 02474" into the 4 parts Census wants
    parts = addr.str.extract(r'^\s*(?P<street>[^,]+),\s*(?P<city>[^,]+),\s*(?P<state>[A-Z]{2})\s*(?P<zip>\d{5})?')

    #build the batch file: id, street, city, state, zip (no header)
    batch = pd.concat([data.index.to_series().rename('id'), parts], axis=1).dropna(subset=['street'])
    print(len(batch), "addresses to send")

    cols = ["id", "input_addr", "match", "match_type", "matched_addr", "coords", "tiger_id", "side"]
    cache = "census_raw_results.csv"
    #the API call takes several minutes, so reuse the saved results if we already have them
    #(ids are the row index from housing.csv, so delete this file if housing.csv ever changes)
    if use_cache and os.path.exists(cache):
        print("using cached geocode results from", cache)
        geo = pd.read_csv(cache, dtype=str)
    else:
        csv_bytes = batch.to_csv(index=False, header=False).encode()
        #send it
        r = requests.post(
            "https://geocoding.geo.census.gov/geocoder/locations/addressbatch",
            files={"addressFile": ("batch.csv", csv_bytes, "text/csv")},
            data={"benchmark": "Public_AR_Current"},
            timeout=900,   # can take several minutes
        )
        print(r.status_code)
        #read the response (no header row)
        geo = pd.read_csv(io.StringIO(r.text), header=None, names=cols, dtype=str)
        geo.to_csv(cache, index=False)   # save right away

    #split "lon,lat" into numbers and merge back by id
    geo[["lon", "lat"]] = geo["coords"].str.split(",", expand=True).astype(float)   # lon comes FIRST
    geo["id"] = geo["id"].astype(int)
    data = data.join(geo.set_index("id")[["lat", "lon", "match"]])

    print(data["match"].value_counts(dropna=False))
    return data


def drop_match(data):
    data = data.drop(columns='match')
    return data


#retrying the addresses that still need coordinates and filling the missing lat/lon with what we get back
def geocode_retry(data, use_cache=True):
    cols = ["id", "input_addr", "match", "match_type", "matched_addr", "coords", "tiger_id", "side"]
    need = data['lat'].isna() & data['address'].notna()

    # fixed: stop at the comma
    addr2 = data.loc[need, 'address'].str.replace(r'\s+(FLOOR|UNIT|APT|STE|#)\s*[^\s,]+', '', regex=True, case=False)
    print(addr2.head().tolist())   # check: commas should still be there

    parts2 = addr2.str.extract(r'^\s*(?P<street>[^,]+),\s*(?P<city>[^,]+),\s*(?P<state>[A-Z]{2})\s*(?P<zip>\d{5})?')
    retry = pd.concat([addr2.index.to_series().rename('id'), parts2], axis=1).dropna(subset=['street'])
    print(len(retry), "addresses to send")

    cache = "census_retry_results.csv"
    if use_cache and os.path.exists(cache):
        print("using cached retry results from", cache)
        geo2 = pd.read_csv(cache, dtype=str)
    else:
        r2 = requests.post(
            "https://geocoding.geo.census.gov/geocoder/locations/addressbatch",
            files={"addressFile": ("retry.csv", retry.to_csv(index=False, header=False).encode(), "text/csv")},
            data={"benchmark": "Public_AR_Current"},
            timeout=900,
        )
        geo2 = pd.read_csv(io.StringIO(r2.text), header=None, names=cols, dtype=str)
        geo2.to_csv(cache, index=False)
    print(geo2['match'].value_counts())

    #now fill the missing values in the data df using what we just got; but first give geo2 the index again
    #first need to split up the coords feature into lon,lat
    geo2 = geo2[geo2['match']=='Match'].copy()
    geo2[['lon','lat']] = geo2['coords'].astype(str).str.split(',',expand=True).astype(float)
    #now set the index and then fill na on the data df
    geo2['id'] = geo2['id'].astype(int) #ids come back as strings, need ints to line up with data's index
    res = geo2.set_index('id')[['lon','lat']]
    data['lat'] = data['lat'].fillna(res['lat'])
    data['lon'] = data['lon'].fillna(res['lon'])
    return data


#Imputing the missing lat/lon with the median of their region's lat/lon
def impute_lat_lon(data):
    #getting a list of all the missing lat/lon regions
    regions = data[(data['lat'].isna()) & (data['region'].notna())]['region'].unique().tolist()
    #get the median lat/lon for each region in that list
    region_lat_meds = data.groupby('region')['lat'].median()
    region_lon_meds = data.groupby('region')['lon'].median()
    #create a median column for each region for their lat/lon and use that to impute
    data['median_lat_region'] = data.groupby('region')['lat'].transform('median')
    data['median_lon_region'] = data.groupby('region')['lon'].transform('median')
    #fill the na values with the values from that rows median lat/lon
    data['lat'] = data['lat'].fillna(data['median_lat_region'])
    data['lon'] = data['lon'].fillna(data['median_lon_region'])
    #the only rows left w/o a lat/lon now are the regions that did not have any lat/lon entries so drop them(our data had only 43 of those and they were not even from MA)
    data = data.dropna(subset=['lat','lon'])
    data = data.drop(columns=['median_lat_region','median_lon_region'])
    return data


#Dropping vacant land listings
def drop_land(data):
    #land = no beds (missing or 0), no sqft, and 0 or missing baths
    land = (data['beds'].fillna(0) == 0) & data['sqft'].isna() & (data['baths'].fillna(0) == 0)
    print(land.sum(), 'land listings dropped')
    data = data[~land]
    print(len(data), 'rows left')
    return data


#Dropping duplicate listings (same house scraped twice, ex: listed under both Hyannis and Hyannis Pt)
#dont match on region or lat/lon: the same house can be listed under two regions, and one copy may have real coords while the other got the region median
#so match on the house itself instead. sqft_lot is left out too since one copy can list the lot and the other leave it blank
def drop_duplicates(data):
    dup_cols = ['property_type','beds','baths','sqft','price','year_built']
    dups = data.duplicated(subset=dup_cols, keep='first')
    print(dups.sum(), 'duplicate listings dropped')
    data = data[~dups]
    return data


#Dropping investment/commercial properties, they are not really houses
#single families with over 15 beds are lodging or dorm-style buildings, not luxury homes
#multi families with over 12 beds AND over 4 baths are usually 5+ units, which is legally commercial
#(the baths check keeps big 2-4 unit homes like triple deckers that have lots of beds but few baths)
def drop_investment_properties(data):
    over_single = (data['property_type'] == 'single family') & (data['beds'] > 15)
    over_multi = (data['property_type'] == 'multi family') & (data['beds'] > 12) & (data['baths'] > 4)
    print((over_single | over_multi).sum(), 'investment properties dropped')
    data = data[~(over_single | over_multi)]
    return data


#Dropping big buildings that are commercial or junk entries, not houses
#over 5000 sqft with no beds or no baths (ex: 27,000 sqft Holyoke building with 0 baths)
#or over 5000 sqft for under $40/sqft (ex: 16,668 sqft "single family" for $270k), no real house that big is that cheap
def drop_junk_buildings(data):
    big = data['sqft'] > 5000
    no_rooms = (data['beds'].fillna(0) == 0) | (data['baths'].fillna(0) == 0)
    too_cheap = (data['price'] / data['sqft']) < 40
    junk = big & (no_rooms | too_cheap)
    print(junk.sum(), 'junk big buildings dropped')
    data = data[~junk]
    return data


#Interior features column: multi-hot encoding
def encode_interior_features(data):
    feats = data['interior_features'].dropna().str.lower().str.split(';')
    feats = feats.apply(lambda x: [f.strip() for f in x if f.strip()])
    counts = Counter(feature for row in feats for feature in row) #count each feature's occurences
    #fireplace is in almost all with 8569 occurences and then it drops to 2993
    #fixing the formatting
    data['interior_features'] = (
        data['interior_features'].str.lower()
        .str.replace(r'\s', ' ', regex=True) #replace white space with a single space
        .str.replace(r'hardwood floors?\b','hardwood floors', regex=True) #replaces that last s if not there with plural
        .str.replace(r'granite countertops?\b','granite countertops',regex=True)
        .str.replace(r'tile floors?\b', 'tile floors', regex=True)
    )
    #these are the features im going to keep in encoding
    keep_feats = ['carpet','hardwood floors','stainless steel','walk-in closet','laminate','marble','skylight','granite countertops','vaulted ceiling','crown molding','tile floors','bay window']
    #create a yes/no column for each of these interior features and check if each house has each one
    curr_feats = data['interior_features'].fillna('') #fill na with empty str so we can iterate through and mark if it has each feature or not
    for feat in keep_feats:
        col = f"int_{feat.replace(' ','_').replace('-','_')}"
        data[col] = curr_feats.apply(lambda house: int(feat in house))
    #drop interior features because no longer needed
    data = data.drop(columns='interior_features')
    return data


#Appliances: multi-hot encoding
def encode_appliances(data):
    #get the number of occurences of each item in appliances
    apps = data['appliances'].dropna().str.lower().str.split(';')
    apps = apps.apply(lambda row: [app.strip() for app in row if app.strip()])
    counts = Counter(app for row in apps for app in row) #keeps track of how many times each is used
    #the appliances I will be tracking for each house:
    keep_apps = ['washer','oven','dryer','refrigerator','dishwasher','microwave']
    #split each house into a list so 'washer' does not match 'dishwasher'
    curr_apps = data['appliances'].fillna('').str.lower().str.split(';').apply(lambda row: [a.strip() for a in row if a.strip()])
    #now going through and creating a 1/0 col for each of these to keep track of which house has them (col by col)
    for app in keep_apps:
        app_col = 'app_' + app #create the name to use below
        data[app_col] = curr_apps.apply(lambda house: int(app in house))
    #drop the feature now
    data = data.drop(columns='appliances')
    return data


#Other rooms: multi-hot encoding
def encode_other_rooms(data):
    #first need to go through and get each room's count
    rooms = data['other_rooms'].dropna().str.lower().str.split(';')
    rooms = rooms.apply(lambda h:[room.strip() for room in h if room.strip()])
    room_counts = Counter(room for house in rooms for room in house) #giving each a count
    top_20 = room_counts.most_common(20)
    keep_rooms = ['living room','office','dining room','den','family room','basement','bonus room']
    #get the current col and then iterate over to create the new "tally" features
    curr_rooms = data['other_rooms'].fillna('').str.lower().str.split(';').apply(lambda h: [r.strip() for r in h if r.strip()])
    for room in keep_rooms:
        col = 'room_' + room.replace(' ', '_') #replace spaces with underscore
        data[col] = curr_rooms.apply(lambda house: int(room in house)) #goes down 'other_rooms' and gives a 1 if any of the rooms are in our keep_rooms list
    #now we can delete the other_rooms col
    data = data.drop(columns='other_rooms')
    return data


#** Doing electric first:
def encode_utilities_electric(data):
    elec = data['utilities_Electric'].fillna('').str.lower()

    # [^,]* = "anything except a comma", so only the item containing "200 amp(s)" gets replaced
    elec = elec.str.replace(r'[^,]*\b200 amps?\b[^,]*', '200+ amp service', regex=True)

    elec = elec.str.split(',').apply(lambda house: [u.strip() for u in house if u.strip()])

    counts_elec = Counter(u for house in elec for u in house)

    keep_elec = ['circuit breakers','200+ amp service','100 amp service','220 volts',
                 '110 volts','generator connection','generator']
    for util in keep_elec:
        col = 'elec_' + util.replace(' ', '_')
        data[col] = elec.apply(lambda house: int(util in house))

    data = data.drop(columns='utilities_Electric')
    return data


#** Doing sewer now-- much simpler only making 4 one hot encoded cols for the top 4 most common values
def encode_utilities_sewer(data):
    sewer = data['utilities_Sewer'].fillna('').str.lower()
    sewer = sewer.str.split(',').apply(lambda house: [util.strip() for util in house if util.strip()])
    counts_sew = Counter(util for house in sewer for util in house)
    keep_sewer = ['public sewer','private sewer','septic tank','other','inspection required for sale']
    #create the columns
    for kept in keep_sewer:
        col = 'sewer_' + kept.replace(' ', '_')
        data[col] = sewer.apply(lambda house: int(kept in house))
    data = data.drop(columns=['utilities_Sewer'])
    return data


#** Doing water now-- same multi encoding because only a couple are needed
def encode_utilities_water(data):
    water = data['utilities_Water'].fillna('').str.lower()
    water = water.str.split(',').apply(lambda h: [house.strip() for house in h if house.strip()])
    counter_water = Counter(r for w in water for r in w)
    keep_water = ['public','private','well','other']
    for keep in keep_water:
        col = 'water_' + keep
        data[col] = water.apply(lambda house: int(keep in house))
    data = data.drop(columns=['utilities_Water'])
    return data


#** Doing utlities now-- same as the others
def encode_utilities_utilities(data):
    utils = data['utilities_Utilities'].fillna('').str.lower()
    utils = utils.str.split(',').apply(lambda house: [h.strip() for h in house if h.split()])
    counter_util = Counter(util for house in utils for util in house)
    keep_util = ['washer hookup','for gas range','for electric dryer','for electric range','for electric oven','icemaker connection','for gas oven','for gas dryer','generator connection','cable connection']
    for keep in keep_util:
        col = 'util_' + keep.replace(' ', '_')
        data[col] = utils.apply(lambda house: int(keep in house))
    data = data.drop(columns=['utilities_Utilities'])
    return data


#Parking features: multi-hot encoding
def encode_parking_features(data):
    park_feat = data['parking_parking_features'].fillna('').str.lower()
    park_feat = park_feat.str.split(',').apply(lambda house: [h.strip() for h in house if h.strip()])
    counter_park = Counter(park for house in park_feat for park in house)
    #need to condense because some are redundent
    #paved/paved drive, attached/garage - attached, unpaved/ stone/gravel
    park = data['parking_parking_features'].fillna('').str.lower() #using this to replace what is needed
    park = park.str.replace(r'\bpaved drive\b','paved',regex=True).str.replace(r'\bgarage - attached\b','attached',regex=True).str.replace(r'\bstone/gravel\b','unpaved',regex=True).str.replace('&amp;','&').str.replace(r'(^|,\s*)garage(?=\s*,|$)',r'\1off street',regex=True).str.replace(r'\b(common|guest|open)\b','shared',regex=True).str.replace(r'\b(deeded|assigned)\b','exclusive parking',regex=True)
    park = park.str.split(',').apply(lambda h:[a.strip() for a in h if a.strip()])
    counter_park = Counter(p for house in park for p in house)
    keep_park = ['paved', 'off street', 'attached', 'garage door opener', 'exclusive parking',
                 'under', 'detached', 'storage', 'shared', 'garage faces side', 'driveway',
                 'unpaved', 'workshop in garage', 'on street', 'heated garage', 'tandem',
                 'garaged & off-street', 'oversized']
    for keep in keep_park:
        col = 'park_' + keep.replace(' ', '_')
        data[col] = park.apply(lambda house: int(keep in house))
    data = data.drop(columns=['parking_parking_features'])
    return data


#Imputing the sqft and sqft_lot features with the median from the property_type
def impute_sqft(data):
    prop_type_sqfts = data.groupby('property_type')['sqft'].transform('median')
    prop_type_sqft_totals = data.groupby('property_type')['sqft_lot'].transform('median')

    data['sqft'] = data['sqft'].fillna(prop_type_sqfts)
    data['sqft_lot'] = data['sqft_lot'].fillna(prop_type_sqft_totals)
    return data


#Imputing walk score, bike score, transit score with the median score from the same region
def impute_scores(data):
    bike_score_med_regions = data.groupby('region')['bike_score'].transform('median')
    walk_score_med_regions = data.groupby('region')['walk_score'].transform('median')
    transit_score_med_regions = data.groupby('region')['transit_score'].transform('median')

    data['bike_score'] = data['bike_score'].fillna(bike_score_med_regions)
    data['walk_score'] = data['walk_score'].fillna(walk_score_med_regions)
    data['transit_score'] = data['transit_score'].fillna(transit_score_med_regions)
    return data


#Adding a transit_score_missing flag feature and imputing transit score with 0
def impute_transit_missing(data):
    missing_transit = data['transit_score'].isna()
    data['transit_score_missing'] = (missing_transit).astype(int)
    data['transit_score'] = data['transit_score'].fillna(0)
    return data


#Imputing the school distances with the median from each house's region
def impute_school_distances(data):
    elem_med_dist_region = data.groupby('region')['elementary_school_distance'].transform('median')
    mid_med_dist_region = data.groupby('region')['middle_school_distance'].transform('median')
    high_med_dist_region = data.groupby('region')['high_school_distance'].transform('median')

    data['elementary_school_distance'] = data['elementary_school_distance'].fillna(elem_med_dist_region)
    data['middle_school_distance'] = data['middle_school_distance'].fillna(mid_med_dist_region)
    data['high_school_distance'] = data['high_school_distance'].fillna(high_med_dist_region)

    #filling the rest with the median from each school
    elem_dist_med = data['elementary_school_distance'].median()
    mid_dist_med = data['middle_school_distance'].median()
    high_dist_med = data['high_school_distance'].median()

    data['elementary_school_distance'] = data['elementary_school_distance'].fillna(elem_dist_med)
    data['middle_school_distance'] = data['middle_school_distance'].fillna(mid_dist_med)
    data['high_school_distance'] = data['high_school_distance'].fillna(high_dist_med)
    return data


#Imputing the risk scores with the median from that region
def impute_disaster_risks(data):
    flood_med_reg = data.groupby('region')['flood_risk'].transform('median')
    fire_med_reg = data.groupby('region')['fire_risk'].transform('median')
    wind_med_reg = data.groupby('region')['wind_risk'].transform('median')
    air_med_reg = data.groupby('region')['air_risk'].transform('median')
    heat_med_reg = data.groupby('region')['heat_risk'].transform('median')

    data['flood_risk'] = data['flood_risk'].fillna(flood_med_reg)
    data['fire_risk'] = data['fire_risk'].fillna(fire_med_reg)
    data['wind_risk'] = data['wind_risk'].fillna(wind_med_reg)
    data['air_risk'] = data['air_risk'].fillna(air_med_reg)
    data['heat_risk'] = data['heat_risk'].fillna(heat_med_reg)

    #rest are filled the normal median
    flood_med = data['flood_risk'].median()
    fire_med = data['fire_risk'].median()
    wind_med = data['wind_risk'].median()
    air_med = data['air_risk'].median()
    heat_med = data['heat_risk'].median()

    data['flood_risk'] = data['flood_risk'].fillna(flood_med)
    data['fire_risk'] = data['fire_risk'].fillna(fire_med)
    data['wind_risk'] = data['wind_risk'].fillna(wind_med)
    data['air_risk'] = data['air_risk'].fillna(air_med)
    data['heat_risk'] = data['heat_risk'].fillna(heat_med)
    return data


#For parking garage spaces adding a missing flag and then imputing with 0
def impute_parking_garage_spaces(data):
    data['garage_parking_missing'] = (data['parking_garage_spaces'].isna()).astype(int)
    data['parking_garage_spaces'] = data['parking_garage_spaces'].fillna(0)
    return data


#Cleaning up the states: dropping any house not from MA
#also need to drop one stray house from outside the country
def keep_ma_only(data):
    #gets rid of the non MA addresses
    adds = data['address'].copy()
    ma_rows = adds.str.contains(r', \s*MA\b',na=False) #gets all MA rows
    #now need to filter by the nearby cities for the no address rows
    ma_groups = [
    'Arlington; Cambridge; Everett; Framingham; Lowell',
    'Cambridge; Everett; Framingham; Lowell; Malden',
    'Boston; Chelsea; Revere; Winthrop',
    'Abington; Bridgewater; Brockton; Hingham; Marshfield',
    'Braintree; Brookline; Franklin; Needham; Norwood',
    'Barnstable; Bourne; Brewster; Chatham; Dennis',
    'Andover; Beverly; Haverhill; Lawrence; Lynn',
    'Fitchburg; Gardner; Grafton; Holden; Leominster',
    'Agawam; Chicopee; East Longmeadow; Holyoke; Longmeadow',
    'Adams; Cheshire; Dalton; Great Barrington; Lee',
    'Attleboro; Dartmouth; Easton; Fall River; Mansfield',
    'Nantucket',
    'Buckland; Conway; Greenfield; Leverett; Montague',
    'Aquinnah; Chilmark; Edgartown; Gosnold; Oak Bluffs',
    'Amherst; Belchertown; Easthampton; Granby; Hadley',
    ] #all the cities that are in MA
    no_add_ma_city = (data['address'].isna()) & (data['nearby_cities'].isin(ma_groups))
    data = data[ma_rows | no_add_ma_city]
    return data
    


#Property history: turn each event into a dict, then get the last sold price, last sold year, number times sold, number price changes
#now clean each object: turn into real dates, strip $ from prices
def clean_histories(data):
    #first convert each date into pandas datetime
    data = data.apply(lambda house: [{**event, 'date': pd.to_datetime(event['date'])} for event in house])
    #now strip anything that is not a number or a period(decimal) from the price
    data = data.apply(lambda house: [{**event, 'price': pd.to_numeric(re.sub(r'[^\d.]','',event['price']))} for event in house])
    return data


#function to get the last sold price, last sold year, number times sold, number price changes
#runs for each row in the apply for the column and builds a series and then the series are stacked into a df and we then join it onto our current df
def history_features(house):
    no_events = pd.Series({'last_sold_price':np.nan, 'last_sold_year': np.nan, 'num_times_sold': 0, 'num_price_changes': 0, 'never_sold': 1})
    #if there are no events return the nan series for this house
    if len(house) == 0: return no_events

    #LAST SOLD PRICE, LAST SOLD YEAR
    house = sorted(house, key=lambda event: event['date'], reverse=True) #sorts so the newest date is in the front
    #need to loop through each houses events and grab only the sold objects for each house, but make sure the date is after the first listed for sale date
    #this is because that is the current listing so the price would be leakage
    current_date = house[0]['date']
    for e in house:
        if e['event'].lower() == 'listed for sale':
            current_date = e['date']
            break
    keep_sold = [event for event in house if (event['date']<current_date) & (event['event'].lower()=='sold')]
    last_price, last_year,num_sold,never_sold,num_price_changes = np.nan, np.nan,0,1,0 #will fill in below
    #will be empty if no previous sellings of the house
    if len(keep_sold) >= 1:
        last_price = keep_sold[0]['price'] #last price
        #sales under $10k ($1, $100, etc) are family/trust transfers, not real market sales, so treat the price as unknown
        if last_price < 10000: last_price = np.nan
        last_year = keep_sold[0]['date'].year #last year
        num_sold = len(keep_sold) #length is number of sellings
        never_sold = 0 # at least once
    #NUMBER OF PRICE CHANGES
    price_changed = [event for event in house if (event['event'].lower() == 'price change') & (event['date'] < current_date)]
    num_price_changes = len(price_changed)

    return pd.Series({
        'last_sold_price': last_price,
        'last_sold_year': last_year,
        'num_times_sold': num_sold,
        'num_price_changes': num_price_changes,
        'never_sold': never_sold
    })


def add_history_features(data):
    prop_history_list = data['property_history'].copy().fillna('').str.split(';').apply(lambda house: [h.strip() for h in house if h.strip()])
    #now go throuh each history in each house (row) and turn them into dicts one at a time. So each house is going to be an array of python dicts for their history
    prop_history_list = prop_history_list.apply(lambda house: [ast.literal_eval(mark) for mark in house])
    #about half the houses have their whole history listed twice, so drop exact duplicate events (keeps order) so the counts are not doubled
    prop_history_list = prop_history_list.apply(lambda house: list({tuple(event.items()): event for event in house}.values()))
    prop_history_list = clean_histories(prop_history_list)
    history_feats_df = prop_history_list.apply(history_features) #gives df back of each rows new features
    data = data.join(history_feats_df).drop(columns='property_history') #dont need it after this
    return data


#dropping address before the train/test split
def drop_address(data):
    data = data.drop(columns='address')
    return data

#getting the distance to Boston in miles using lat/lon and the haversine formula
def dist_to_boston(df):
    # Round Boston coordinates to 4 decimals
    LAT_BOSTON, LON_BOSTON = round(42.36124193451056, 4), round(-71.05800432497628, 4)

    # Set R to 3958.8 for miles, it's Earth's radius
    R = 3958.8
    
    # Copy lat/lon and convert everything to radians
    all_lat_lon = np.radians(df[['lat', 'lon']].copy())
    LAT_BOSTON, LON_BOSTON = np.radians(LAT_BOSTON), np.radians(LON_BOSTON)
    
    # Save coordinate differences in new columns so we keep original 'lat' for cosine later
    delta_lat = all_lat_lon['lat'] - LAT_BOSTON
    delta_lon = all_lat_lon['lon'] - LON_BOSTON
    
    # Take sin of (delta_lat / 2) and square it
    sin_lat_sq = np.sin(delta_lat / 2) ** 2
    sin_lon_sq = np.sin(delta_lon / 2) ** 2

    # multiply cosine of df lat, cosine of boston lat, and the squared sin of delta lon
    a = sin_lat_sq + (np.cos(all_lat_lon['lat']) * np.cos(LAT_BOSTON) * sin_lon_sq)

    #central angle c
    c = np.arctan2(np.sqrt(a),np.sqrt(1-a)) * 2
    
    #final distance
    final_distance = R * c
    df['distance_to_boston'] = final_distance
    return df


#Distance to Worcester function for central mass since its the 2nd biggest city
def dist_to_worcester(df):
    # Round Boston coordinates to 4 decimals
    LAT_WORCESTER, LON_WORCESTER = round(42.26263990313221, 4), round(-71.80177893489135, 4)

    # Set R to 3958.8 for miles, it's Earth's radius
    R = 3958.8

    # Copy lat/lon and convert everything to radians
    all_lat_lon = np.radians(df[['lat', 'lon']].copy())
    LAT_WORCESTER, LON_WORCESTER = np.radians(LAT_WORCESTER), np.radians(LON_WORCESTER)

    # Save coordinate differences in new columns so we keep original 'lat' for cosine later
    delta_lat = all_lat_lon['lat'] - LAT_WORCESTER
    delta_lon = all_lat_lon['lon'] - LON_WORCESTER

    # Take sin of (delta_lat / 2) and square it
    sin_lat_sq = np.sin(delta_lat / 2) ** 2
    sin_lon_sq = np.sin(delta_lon / 2) ** 2

    # multiply cosine of df lat, cosine of boston lat, and the squared sin of delta lon
    a = sin_lat_sq + (np.cos(all_lat_lon['lat']) * np.cos(LAT_WORCESTER) * sin_lon_sq)

    #central angle c
    c = np.arctan2(np.sqrt(a),np.sqrt(1-a)) * 2

    #final distance
    final_distance = R * c
    df['distance_to_worcester'] = final_distance
    return df


#Adding feature for bath to bed ratio-- number beds / number baths per house
def bath_to_bed(data):
    beds = data['beds']
    baths = data['baths']
    ratios = np.where((beds.notna() & baths.notna()) & (beds != 0), baths/beds, np.nan)
    data['bath_bed_ratio'] = ratios
    return data


#Land to house sqft feature (uses sqft_lot and sqft). Trying to find relationship between the amount of land someone has and the size of their house
def lot_to_sqft(df):
    lots = df['sqft_lot']
    sqft = df['sqft']
    ratios = np.where((lots.notna() & sqft.notna()) & (sqft != 0), lots/sqft, np.nan)
    df['lot_sqft_ratio'] = ratios
    return df


#capping my prices at 30 million dollars because much more than that is very uncommon
def drop_high_prices(df):
    above_30 = df['price']>30000000
    df = df[~above_30]
    return df

#runs every cleaning/encoding step in the same order as the notebook
def clean_data(data):
    data = data.copy() #using a copy of the df
    data = drop_unused_cols(data)
    data = clean_sqft_lot(data)
    data = clean_sqft(data)
    data = clean_payment_and_price(data)
    data = drop_low_price(data)
    data = drop_high_prices(data)
    data = keep_ma_only(data)
    data = clean_property_type(data)
    data = clean_price_per_sqft(data)
    data = clean_year_built(data)
    data = clean_parking_total_spaces(data)
    data = convert_score(data)
    data = distance_convert(data)
    data = convert_disaster_risk(data)
    data = clean_parking_uncovered_spaces(data)
    data = clean_parking_garage_spaces(data)
    data = drop_price_per_sqft(data)
    data = geocode_addresses(data)
    data = drop_match(data)
    data = geocode_retry(data)
    data = impute_lat_lon(data)
    data = drop_land(data)
    data = drop_duplicates(data)
    data = drop_investment_properties(data)
    data = drop_junk_buildings(data)
    data = encode_interior_features(data)
    data = encode_appliances(data)
    data = encode_other_rooms(data)
    data = encode_utilities_electric(data)
    data = encode_utilities_sewer(data)
    data = encode_utilities_water(data)
    data = encode_utilities_utilities(data)
    data = encode_parking_features(data)
    data = impute_sqft(data)
    data = impute_scores(data)
    data = impute_transit_missing(data)
    data = impute_school_distances(data)
    data = impute_disaster_risks(data)
    data = impute_parking_garage_spaces(data)
    data = add_history_features(data)
    data = drop_address(data)
    data = dist_to_boston(data)
    data = dist_to_worcester(data)
    data = bath_to_bed(data)
    data = lot_to_sqft(data)
    return data
