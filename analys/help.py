# Helper functions
import pandas as pd


def create_window(data, nr_months, delay=0, val_start=None):
    """ Skapar modelleringsfönster

    data      : DataFrame eller Series med datumindex
    nr_months : fönstrets längd i månader, None = från datans början
    delay     : antal månader fönstret flyttas bakåt
    val_start : valideringsstart, None = efter sista dagen i data

    Returnerar den utskurna delen av data.
    """
    if val_start is None:
        val_start = data.index[-1] + pd.Timedelta(days=1) # Sätter val_start till x månader efter första datapunkten
    first_validation = pd.Timestamp(val_start) - pd.DateOffset(months=delay)  # dagen efter fönstret
    end = first_validation - pd.Timedelta(days=1)

    if nr_months is None:
        start = data.index[0]
    else:
        start = first_validation - pd.DateOffset(months=nr_months)

    return data.loc[start:end] # Reurnerar en utskuren del. 
