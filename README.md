# ML Course - Social Media Data Analysis Project

This project demonstrates data fetching from APIs, data processing, and visualization using Python. It fetches social media-like data from JSONPlaceholder API, processes it, and creates visualizations to analyze user distribution by cities.

## 📋 Project Overview

The project consists of two main components:
- **Data Fetching**: Retrieves posts and users data from JSONPlaceholder API
- **Data Analysis**: Processes the data and creates visualizations showing city distribution

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- Git (for cloning the repository)

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd "ML Course"
```

### 2. Create and Activate Virtual Environment

#### On macOS/Linux:
```bash
# Create virtual environment
python3 -m venv ml_course_env

# Activate virtual environment
source ml_course_env/bin/activate
```

#### On Windows:
```bash
# Create virtual environment
python -m venv ml_course_env

# Activate virtual environment
ml_course_env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📦 Dependencies

The project uses the following Python packages:
- `pandas>=2.0.0` - Data manipulation and analysis
- `matplotlib>=3.5.0` - Data visualization
- `requests>=2.28.0` - HTTP requests for API calls

## 🔧 Usage

### Step 1: Fetch Data from API

Run the data fetching script to download and merge posts and users data:

```bash
python fetch_data_api.py
```

**What this script does:**
- Fetches posts data from `https://jsonplaceholder.typicode.com/posts`
- Fetches users data from `https://jsonplaceholder.typicode.com/users`
- Merges the datasets based on user ID
- Saves the merged data to `datasets/social_media_data.csv`
- Creates the `datasets/` directory if it doesn't exist

### Step 2: Analyze and Visualize Data

Run the data analysis script to process the data and create visualizations:

```bash
python consume_data_api.py
```

**What this script does:**
- Loads the social media data from the CSV file
- Extracts city information from the address field
- Counts posts by city and identifies the top 10 cities
- Creates a pie chart visualization showing the distribution
- Displays the chart using matplotlib

## 📁 Project Structure

```
ML Course/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── fetch_data_api.py           # Data fetching script
├── consume_data_api.py         # Data analysis and visualization script
└── datasets/
    └── social_media_data.csv   # Generated dataset (after running fetch script)
```

## 📊 Expected Output

After running both scripts, you will:

1. **Data File**: A CSV file (`datasets/social_media_data.csv`) containing merged posts and users data
2. **Visualization**: A pie chart showing the top 10 cities by number of posts
3. **Data Insights**: Visual representation of user distribution across different cities

## 🛠️ Troubleshooting

### Common Issues:

1. **Import Error**: Make sure you've activated the virtual environment and installed all dependencies
   ```bash
   source ml_course_env/bin/activate  # On macOS/Linux
   pip install -r requirements.txt
   ```

2. **File Not Found Error**: Ensure you run `fetch_data_api.py` before `consume_data_api.py`

3. **API Connection Issues**: Check your internet connection if the data fetching fails

4. **Display Issues**: If the plot doesn't show, you might need to install additional GUI backends:
   ```bash
   pip install tkinter  # Usually comes with Python
   ```

## 🔄 Workflow

1. **Setup**: Clone repo → Create virtual environment → Install dependencies
2. **Data Collection**: Run `fetch_data_api.py` to get fresh data
3. **Analysis**: Run `consume_data_api.py` to analyze and visualize
4. **Iteration**: Modify scripts as needed for different analyses

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements or additional features.

## 📝 Notes

- The JSONPlaceholder API provides fake data for testing and prototyping
- The dataset includes user information like names, emails, addresses, and their associated posts
- The visualization focuses on geographical distribution of users by city
- Data is automatically saved in CSV format for further analysis

## 🚪 Deactivating Virtual Environment

When you're done working on the project:

```bash
deactivate
```

This will return you to your system's default Python environment.
