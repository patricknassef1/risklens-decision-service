'''RiskLens demo: a form that shows the probability and the recommended action separately.

Run from the project root: streamlit run streamlit_app.py
'''

import json
from pathlib import Path

import requests
import streamlit as st

from src.config import load_config
from src.predict import load_bundle, score

cfg = load_config()
r = cfg['ranges']
JOB = ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
       'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown']
EDU = ['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 'illiterate', 'professional.course',
       'university.degree', 'unknown']
MONTH = ['mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

st.set_page_config(page_title='RiskLens decision service', page_icon=':bar_chart:')
st.title('RiskLens: should this client be called?')
st.caption('Decision support on the UCI Bank Marketing data. Synthetic costs, not a real pricing tool.')


@st.cache_resource
def get_bundle():
    '''Load the model once per session, not on every rerun.'''
    return load_bundle(cfg['paths']['model'])


try:
    typical = json.loads(Path(cfg['paths']['metrics']).read_text())
    base_cost = typical['test']['at_threshold']['total_cost']
except Exception:
    base_cost = None

use_api = st.sidebar.toggle('Ask the API instead of the local model', value=False)
api_url = st.sidebar.text_input('API address', value='http://localhost:8000')

with st.form('client'):
    st.subheader('Client')
    col1, col2 = st.columns(2)
    age = col1.number_input('Age', min_value=r['age_min'], max_value=r['age_max'], value=35)
    job = col2.selectbox('Job', JOB)
    marital = col1.selectbox('Marital status', ['divorced', 'married', 'single', 'unknown'])
    education = col2.selectbox('Education', EDU)
    default = col1.selectbox('Credit in default', ['no', 'unknown', 'yes'])
    housing = col2.selectbox('Housing loan', ['no', 'unknown', 'yes'])
    loan = col1.selectbox('Personal loan', ['no', 'unknown', 'yes'])
    contact = col2.selectbox('Contact type', ['cellular', 'telephone'])
    month = col1.selectbox('Last contact month', MONTH)
    day_of_week = col2.selectbox('Last contact day', ['mon', 'tue', 'wed', 'thu', 'fri'])
    campaign = col1.number_input('Contacts this campaign', min_value=r['campaign_min'],
                                 max_value=r['campaign_max'], value=2)
    pdays = col2.number_input('Days since last campaign contact (999 = never)',
                              min_value=r['pdays_min'], max_value=r['pdays_max'], value=999)
    previous = col1.number_input('Contacts before this campaign', min_value=r['previous_min'],
                                 max_value=r['previous_max'], value=0)
    poutcome = col2.selectbox('Previous campaign outcome',
                              ['nonexistent', 'failure', 'success'])
    st.subheader('Economic context')
    emp_var_rate = st.number_input('Employment variation rate', min_value=-5.0, max_value=3.0,
                                   value=1.1, step=0.1)
    cons_price_idx = st.number_input('Consumer price index', min_value=90.0, max_value=96.0,
                                     value=93.9, step=0.01)
    cons_conf_idx = st.number_input('Consumer confidence index', min_value=-55.0, max_value=-20.0,
                                    value=-36.4, step=0.1)
    euribor3m = st.number_input('3-month Euribor', min_value=0.0, max_value=6.0, value=4.85,
                                step=0.01)
    nr_employed = st.number_input('Number of employees (thousands)', min_value=4900.0,
                                  max_value=5300.0, value=5191.0, step=0.1)
    submitted = st.form_submit_button('Score this client')

if submitted:
    payload = {
        'age': int(age), 'job': job, 'marital': marital, 'education': education,
        'default': default, 'housing': housing, 'loan': loan, 'contact': contact,
        'month': month, 'day_of_week': day_of_week, 'campaign': int(campaign),
        'pdays': int(pdays), 'previous': int(previous), 'poutcome': poutcome,
        'emp.var.rate': float(emp_var_rate), 'cons.price.idx': float(cons_price_idx),
        'cons.conf.idx': float(cons_conf_idx), 'euribor3m': float(euribor3m),
        'nr.employed': float(nr_employed),
    }
    if use_api:
        try:
            response = requests.post(f'{api_url}/predict', json=payload, timeout=5)
            if response.status_code == 422:
                st.error('The API rejected this input: ' +
                         ', '.join(e['loc'][-1] for e in response.json()['detail']))
                st.stop()
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            st.error(f'The API is not answering ({exc.__class__.__name__}). '
                     'Start it with: python -m uvicorn app.main:app --port 8000')
            st.stop()
    else:
        result = score(get_bundle(), payload)

    col1, col2 = st.columns(2)
    col1.metric('Probability of subscribing', f"{result['probability']:.1%}")
    col2.metric('Recommended action', result['decision'].upper())
    st.caption(f"Decision rule: call when the probability is at or above "
               f"{result['threshold']:.2f}, the threshold that minimises the cost of calls plus "
               f"missed subscribers.")
    if base_cost is not None:
        st.info(f'On the test split this rule costs {base_cost:,.0f} cost units, against '
                f'a 0.5 threshold which costs more because it misses most subscribers.')
