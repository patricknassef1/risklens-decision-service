'''Request and response schemas for the RiskLens decision API.

Every bound below comes from the training data's measured range (config.toml [ranges] for the four
integers, the dataset's own min and max for the five economic indicators), so a request that could
never appear in training is rejected instead of scored. extra='forbid' catches a misspelled field.
'''

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClientFeatures(BaseModel):
    '''One client to score, exactly the fields the model was trained on.'''

    age: int = Field(ge=17, le=98, description='Client age in years')
    job: Literal['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
                 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown']
    marital: Literal['divorced', 'married', 'single', 'unknown']
    education: Literal['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 'illiterate',
                       'professional.course', 'university.degree', 'unknown']
    default: Literal['no', 'unknown', 'yes']
    housing: Literal['no', 'unknown', 'yes']
    loan: Literal['no', 'unknown', 'yes']
    contact: Literal['cellular', 'telephone']
    month: Literal['mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    day_of_week: Literal['mon', 'tue', 'wed', 'thu', 'fri']
    campaign: int = Field(ge=1, le=56, description='Contacts made during this campaign')
    pdays: int = Field(ge=0, le=999, description='Days since the previous campaign contact, 999 = never')
    previous: int = Field(ge=0, le=7, description='Contacts before this campaign')
    poutcome: Literal['failure', 'nonexistent', 'success']
    emp_var_rate: float = Field(ge=-5.0, le=3.0, alias='emp.var.rate',
                                description='Employment variation rate')
    cons_price_idx: float = Field(ge=90.0, le=96.0, alias='cons.price.idx',
                                  description='Consumer price index')
    cons_conf_idx: float = Field(ge=-55.0, le=-20.0, alias='cons.conf.idx',
                                 description='Consumer confidence index')
    euribor3m: float = Field(ge=0.0, le=6.0, description='3-month Euribor rate')
    nr_employed: float = Field(ge=4900.0, le=5300.0, alias='nr.employed',
                               description='Number of employees, thousands')

    model_config = ConfigDict(extra='forbid', populate_by_name=True)


class DecisionResponse(BaseModel):
    '''What the service answers: the probability, the rule it was judged against, and the action.'''

    probability: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    decision: Literal['call', 'skip']
