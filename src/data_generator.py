"""
Comprehensive data generator for seizure prediction model.
Generates FHIR-compliant data, lab results, sleep cycles, and daily monitoring data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker
import json
import random
from typing import Dict, List, Tuple
import uuid

fake = Faker()
random.seed(42)
np.random.seed(42)

class SeizureDataGenerator:
    def __init__(self, patient_id: str = None):
        self.patient_id = patient_id or str(uuid.uuid4())
        self.start_date = datetime.now() - timedelta(days=270)  # 9 months ago
        self.end_date = datetime.now()
        
    def generate_patient_fhir(self) -> Dict:
        """Generate FHIR-compliant patient resource"""
        return {
            "resourceType": "Patient",
            "id": self.patient_id,
            "identifier": [
                {
                    "use": "usual",
                    "type": {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v2-0203",
                                "code": "MR",
                                "display": "Medical Record Number"
                            }
                        ]
                    },
                    "value": f"MRN-{random.randint(100000, 999999)}"
                }
            ],
            "name": [
                {
                    "use": "official",
                    "family": fake.last_name(),
                    "given": [fake.first_name()]
                }
            ],
            "gender": random.choice(["male", "female"]),
            "birthDate": fake.date_of_birth(minimum_age=18, maximum_age=65).isoformat(),
            "address": [
                {
                    "use": "home",
                    "line": [fake.street_address()],
                    "city": fake.city(),
                    "state": fake.state(),
                    "postalCode": fake.zipcode(),
                    "country": "US"
                }
            ]
        }
    
    def generate_lab_results(self) -> List[Dict]:
        """Generate monthly lab results for 9 months"""
        lab_results = []
        
        # Generate monthly lab dates
        current_date = self.start_date
        while current_date <= self.end_date:
            # Add some variation to lab dates (within ±5 days of monthly target)
            lab_date = current_date + timedelta(days=random.randint(-5, 5))
            
            # Blood glucose (fasting): Normal 70-100 mg/dL, pre-diabetic 100-125, diabetic >125
            glucose_base = random.choice([85, 110, 140])  # Mix of normal, pre-diabetic, diabetic
            glucose_value = max(50, glucose_base + random.normalvariate(0, 15))
            
            # Sodium levels: Normal 135-145 mEq/L
            sodium_value = random.normalvariate(140, 3)
            sodium_value = max(130, min(150, sodium_value))
            
            # HbA1c: Normal <5.7%, pre-diabetic 5.7-6.4%, diabetic ≥6.5%
            hba1c_value = random.normalvariate(6.2, 0.8)
            hba1c_value = max(4.5, min(12.0, hba1c_value))
            
            lab_entry = {
                "resourceType": "Observation",
                "id": str(uuid.uuid4()),
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "laboratory",
                                "display": "Laboratory"
                            }
                        ]
                    }
                ],
                "subject": {
                    "reference": f"Patient/{self.patient_id}"
                },
                "effectiveDateTime": lab_date.isoformat(),
                "component": [
                    {
                        "code": {
                            "coding": [
                                {
                                    "system": "http://loinc.org",
                                    "code": "33747-0",
                                    "display": "Glucose [Mass/volume] in Blood"
                                }
                            ]
                        },
                        "valueQuantity": {
                            "value": round(glucose_value, 1),
                            "unit": "mg/dL",
                            "system": "http://unitsofmeasure.org",
                            "code": "mg/dL"
                        }
                    },
                    {
                        "code": {
                            "coding": [
                                {
                                    "system": "http://loinc.org",
                                    "code": "2951-2",
                                    "display": "Sodium [Moles/volume] in Serum or Plasma"
                                }
                            ]
                        },
                        "valueQuantity": {
                            "value": round(sodium_value, 1),
                            "unit": "mEq/L",
                            "system": "http://unitsofmeasure.org",
                            "code": "mEq/L"
                        }
                    },
                    {
                        "code": {
                            "coding": [
                                {
                                    "system": "http://loinc.org",
                                    "code": "4548-4",
                                    "display": "Hemoglobin A1c/Hemoglobin.total in Blood"
                                }
                            ]
                        },
                        "valueQuantity": {
                            "value": round(hba1c_value, 1),
                            "unit": "%",
                            "system": "http://unitsofmeasure.org",
                            "code": "%"
                        }
                    }
                ]
            }
            
            lab_results.append(lab_entry)
            current_date += timedelta(days=30)  # Next month
            
        return lab_results
    
    def generate_daily_glucose_readings(self) -> pd.DataFrame:
        """Generate daily blood glucose readings for 9 months"""
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        # Base glucose pattern with seasonal variation
        glucose_readings = []
        
        for i, date in enumerate(dates):
            # Simulate different glucose patterns
            # Morning reading (fasting)
            morning_base = 90 + 20 * np.sin(i * 2 * np.pi / 365)  # Seasonal variation
            morning_glucose = max(60, morning_base + random.normalvariate(0, 15))
            
            # Evening reading (post-meal)
            evening_base = morning_base + 30
            evening_glucose = max(80, evening_base + random.normalvariate(0, 20))
            
            # Random additional readings
            num_readings = random.choice([2, 3, 4])  # 2-4 readings per day
            for reading_num in range(num_readings):
                if reading_num == 0:
                    glucose_value = morning_glucose
                    time_of_day = "morning"
                elif reading_num == num_readings - 1:
                    glucose_value = evening_glucose
                    time_of_day = "evening"
                else:
                    glucose_value = max(70, morning_base + 40 + random.normalvariate(0, 25))
                    time_of_day = "afternoon"
                
                glucose_readings.append({
                    'patient_id': self.patient_id,
                    'date': date,
                    'glucose_mg_dl': round(glucose_value, 1),
                    'time_of_day': time_of_day,
                    'reading_number': reading_num + 1
                })
        
        return pd.DataFrame(glucose_readings)
    
    def generate_sleep_data(self) -> pd.DataFrame:
        """Generate sleep cycle data with random variation between 4-8 hours"""
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        sleep_data = []
        
        for date in dates:
            # Sleep duration between 4-8 hours with some patterns
            # Weekends tend to have slightly more sleep
            is_weekend = date.weekday() >= 5
            base_sleep = 6.5 if is_weekend else 6.0
            
            sleep_duration = np.clip(
                random.normalvariate(base_sleep, 1.0), 
                4.0, 8.0
            )
            
            # Sleep quality score (1-10)
            sleep_quality = max(1, min(10, random.normalvariate(7, 1.5)))
            
            # Bedtime and wake time
            bedtime_hour = random.normalvariate(22.5, 1.0)  # Around 10:30 PM
            bedtime_hour = max(20, min(24, bedtime_hour))
            
            wake_time_hour = bedtime_hour + sleep_duration
            if wake_time_hour >= 24:
                wake_time_hour -= 24
            
            sleep_data.append({
                'patient_id': self.patient_id,
                'date': date,
                'sleep_duration_hours': round(sleep_duration, 1),
                'sleep_quality_score': round(sleep_quality, 1),
                'bedtime_hour': round(bedtime_hour, 1),
                'wake_time_hour': round(wake_time_hour, 1),
                'is_weekend': is_weekend
            })
        
        return pd.DataFrame(sleep_data)
    
    def generate_diet_data(self) -> pd.DataFrame:
        """Generate daily diet and nutrition data"""
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        diet_data = []
        
        for date in dates:
            # Carbohydrate intake (grams per day)
            carb_intake = max(50, random.normalvariate(200, 50))
            
            # Sodium intake (mg per day)
            sodium_intake = max(1000, random.normalvariate(2300, 600))
            
            # Meal timing regularity (1-10 scale)
            meal_regularity = max(1, min(10, random.normalvariate(7, 2)))
            
            # Number of meals
            num_meals = random.choice([2, 3, 4, 5])
            
            # Hydration (glasses of water)
            water_intake = max(2, random.normalvariate(8, 2))
            
            diet_data.append({
                'patient_id': self.patient_id,
                'date': date,
                'carbohydrate_grams': round(carb_intake, 1),
                'sodium_mg': round(sodium_intake, 1),
                'meal_regularity_score': round(meal_regularity, 1),
                'number_of_meals': num_meals,
                'water_glasses': round(water_intake, 1)
            })
        
        return pd.DataFrame(diet_data)
    
    def generate_seizure_events(self, glucose_df: pd.DataFrame, 
                              sleep_df: pd.DataFrame, 
                              diet_df: pd.DataFrame) -> pd.DataFrame:
        """Generate seizure events based on risk factors"""
        seizure_events = []
        
        # Merge all data for analysis
        merged_df = glucose_df.merge(sleep_df, on=['patient_id', 'date'], how='left')
        merged_df = merged_df.merge(diet_df, on=['patient_id', 'date'], how='left')
        
        for _, row in merged_df.iterrows():
            # Calculate seizure probability based on risk factors
            risk_score = 0
            
            # Glucose risk (higher risk for very low or very high glucose)
            if row['glucose_mg_dl'] < 70 or row['glucose_mg_dl'] > 180:
                risk_score += 0.3
            
            # Sleep deprivation risk
            if row['sleep_duration_hours'] < 5:
                risk_score += 0.4
            elif row['sleep_duration_hours'] < 6:
                risk_score += 0.2
            
            # Poor sleep quality
            if row['sleep_quality_score'] < 5:
                risk_score += 0.2
            
            # High sodium intake
            if row['sodium_mg'] > 3000:
                risk_score += 0.15
            
            # Irregular meals
            if row['meal_regularity_score'] < 5:
                risk_score += 0.1
            
            # Random baseline risk
            risk_score += random.uniform(0, 0.1)
            
            # Convert risk score to probability (sigmoid-like function)
            seizure_probability = 1 / (1 + np.exp(-10 * (risk_score - 0.5)))
            
            # Determine if seizure occurs
            has_seizure = random.random() < seizure_probability
            
            if has_seizure:
                # Seizure severity (1-5 scale)
                severity = max(1, min(5, int(random.normalvariate(2.5, 1))))
                
                # Duration in minutes
                duration = max(1, np.random.exponential(3))
                
                seizure_events.append({
                    'patient_id': self.patient_id,
                    'date': row['date'],
                    'seizure_occurred': 1,
                    'severity': severity,
                    'duration_minutes': round(duration, 1),
                    'risk_score': round(risk_score, 3),
                    'probability': round(seizure_probability, 3)
                })
            else:
                seizure_events.append({
                    'patient_id': self.patient_id,
                    'date': row['date'],
                    'seizure_occurred': 0,
                    'severity': 0,
                    'duration_minutes': 0,
                    'risk_score': round(risk_score, 3),
                    'probability': round(seizure_probability, 3)
                })
        
        return pd.DataFrame(seizure_events)
    
    def generate_complete_dataset(self) -> Dict[str, any]:
        """Generate complete dataset for the patient"""
        print(f"Generating data for patient {self.patient_id}...")
        
        # Generate all data components
        patient_fhir = self.generate_patient_fhir()
        lab_results = self.generate_lab_results()
        glucose_df = self.generate_daily_glucose_readings()
        sleep_df = self.generate_sleep_data()
        diet_df = self.generate_diet_data()
        seizure_df = self.generate_seizure_events(glucose_df, sleep_df, diet_df)
        
        return {
            'patient_fhir': patient_fhir,
            'lab_results': lab_results,
            'daily_glucose': glucose_df,
            'sleep_data': sleep_df,
            'diet_data': diet_df,
            'seizure_events': seizure_df
        }

def generate_multiple_patients(num_patients: int = 5) -> Dict[str, any]:
    """Generate data for multiple patients"""
    all_data = {
        'patients_fhir': [],
        'lab_results': [],
        'daily_glucose': pd.DataFrame(),
        'sleep_data': pd.DataFrame(),
        'diet_data': pd.DataFrame(),
        'seizure_events': pd.DataFrame()
    }
    
    for i in range(num_patients):
        print(f"Generating data for patient {i+1}/{num_patients}")
        generator = SeizureDataGenerator()
        patient_data = generator.generate_complete_dataset()
        
        # Aggregate data
        all_data['patients_fhir'].append(patient_data['patient_fhir'])
        all_data['lab_results'].extend(patient_data['lab_results'])
        
        # Concatenate DataFrames
        for df_name in ['daily_glucose', 'sleep_data', 'diet_data', 'seizure_events']:
            if all_data[df_name].empty:
                all_data[df_name] = patient_data[df_name]
            else:
                all_data[df_name] = pd.concat([all_data[df_name], patient_data[df_name]], 
                                            ignore_index=True)
    
    return all_data

if __name__ == "__main__":
    # Generate sample data
    data = generate_multiple_patients(3)
    
    # Save data
    import os
    os.makedirs('../data', exist_ok=True)
    
    # Save FHIR data as JSON
    with open('../data/patients_fhir.json', 'w') as f:
        json.dump(data['patients_fhir'], f, indent=2)
    
    with open('../data/lab_results_fhir.json', 'w') as f:
        json.dump(data['lab_results'], f, indent=2)
    
    # Save DataFrames as CSV
    data['daily_glucose'].to_csv('../data/daily_glucose.csv', index=False)
    data['sleep_data'].to_csv('../data/sleep_data.csv', index=False)
    data['diet_data'].to_csv('../data/diet_data.csv', index=False)
    data['seizure_events'].to_csv('../data/seizure_events.csv', index=False)
    
    print("Data generation complete!")
    print(f"Generated data for {len(data['patients_fhir'])} patients")
    print(f"Total seizure events: {data['seizure_events']['seizure_occurred'].sum()}")
