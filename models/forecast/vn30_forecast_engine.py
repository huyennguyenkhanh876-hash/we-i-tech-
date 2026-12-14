"""VN30 V15: paired sentiment ablation, nested walk-forward and WFE; no prior checkpoint reused."""
from pathlib import Path
import os, re, json, math, random, time, hashlib, copy, itertools, warnings, gc, shutil
import numpy as np, pandas as pd, torch, joblib, optuna
from torch import nn
from torch.nn import functional as NF
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from IPython.display import display
from urllib.parse import urlsplit
from datetime import datetime, timezone
import importlib.metadata as md
TZ='Asia/Ho_Chi_Minh'
EPOCH_UNIT='auto'
HORIZONS={'H05':1,'H30':6,'H60':12}
SESSIONS=[('09:15','11:30'),('13:00','14:30')]
MAX_UNEXPECTED_HISTORY_GAP_MIN=60
MAX_HISTORY_MISSING_BARS=10
PUBLISHED_LAG_MIN=2
PRICE_AUDIT=[]
SEED=2026
RF_FOLDS=3; RF_REPEATS=2; RF_BLOCK_BARS=12
MIN_FEATURE_COVERAGE=.05; MAX_RHO=.92
RF_MAX_TRAIN_ROWS=20000; RF_MAX_PERM_ROWS=1200
PROFILES={'compact':(6,8,1),'standard':(8,12,1),'expanded':(9,14,2)}
BASE_PARAMS={'lookback':48,'hidden_dim':64,'layers':2,'dropout':.1,'lr':.001,'weight_decay':1e-5,'batch_size':128,'spot_weight':.35,'direction_weight':0.}
CAPITAL=100_000_000.; MULTIPLIER=100_000.; TICK=.1
HNX_FEE=2700.; CLEAR_FEE=2550.; BROKER_FEE=2000.; FEE_VAT=.10
PIT_RATE=.001; VSDC_IM=.17; BROKER_MARGIN=.20; SLIPPAGE_TICKS=1
CONTRACT_CAP=1; MARGIN_ALLOCATION=.65; MONTHLY_COLLATERAL_FEE=100_000.
MAX_DD_PCT=20.; BALANCE_MIN_PCT=25.; BALANCE_MAX_PCT=40.; BALANCE_MAX_GAP_PP=15.
MIN_TRADES={'H05':(20,20,20),'H30':(12,12,12),'H60':(8,8,8)}
TAUS=np.array([5.,15.,30.,60.,120.]); NS_MIN=60_000_000_000
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def key(c): return re.sub('[^a-z0-9]','',str(c).lower())

def epoch_unit(x):
    if EPOCH_UNIT!='auto': return EPOCH_UNIT
    x=abs(float(x))
    return 'ns' if x>=1e17 else 'us' if x>=1e14 else 'ms' if x>=1e11 else 's'

def parse_time(v):
    try:
        if pd.isna(v): return pd.NaT
        if isinstance(v,(int,float,np.integer,np.floating)) or re.fullmatch(r'\d{10,19}(?:\.0+)?',str(v).strip()):
            x=int(v) if isinstance(v,(int,np.integer)) or str(v).strip().isdigit() else int(float(v))
            t=pd.to_datetime(x,unit=epoch_unit(x),utc=True)
        else:
            s=str(v).strip()
            if re.match(r'^\d{4}-\d{2}-\d{2}',s): t=pd.Timestamp(s)
            elif re.match(r'^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}',s): t=pd.to_datetime(s,dayfirst=True,errors='raise')
            else: return pd.NaT
        return t.tz_convert(TZ).tz_localize(None) if t.tzinfo else t
    except Exception: return pd.NaT

def parse_series(s):
    s=pd.Series(s); text=s.astype('string').str.strip(); ok=text.notna()
    if not ok.any(): return pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    if text[ok].str.match(r'^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$').all():
        try:
            z=pd.to_datetime(text,format='mixed',errors='coerce').astype('datetime64[ns]')
            if z[ok].notna().any(): return z
        except (TypeError,ValueError): pass
    if text[ok].str.fullmatch(r'\d{10,19}(?:\.0+)?').all():
        vals=pd.to_numeric(text,errors='coerce'); unit=epoch_unit(vals[ok].median())
        if EPOCH_UNIT!='auto' or vals[ok].map(epoch_unit).nunique()==1:
            return pd.to_datetime(vals,unit=unit,utc=True,errors='coerce').dt.tz_convert(TZ).dt.tz_localize(None).astype('datetime64[ns]')
    return s.map(parse_time).astype('datetime64[ns]')

def write_csv(df,p):
    tmp=Path(str(p)+'.tmp'); df.to_csv(tmp,index=False,encoding='utf-8-sig'); os.replace(tmp,p)

def load_ohlcv(paths,kind,convention):
    if convention not in ('bar_start','bar_close'): raise ValueError('Invalid bar convention')
    out=[]
    for p in paths:
        df=pd.read_csv(p,low_memory=False,encoding='utf-8-sig'); cols={key(c):c for c in df.columns}
        def choose(names,required=True):
            c=next((cols[key(n)] for n in names if key(n) in cols),None)
            if c is None and required: raise KeyError(f'{p}: missing {names}; actual={list(df)}')
            return c
        tc=choose(['timestamp','datetime','FDate','Date','bar_time','time']); ts=df[tc]
        if key(tc)=='date' and 'time' in cols and ts.astype(str).str.fullmatch(r'\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}').all(): ts=ts.astype(str)+' '+df[cols['time']].astype(str)
        stamp=parse_series(ts)
        d=pd.DataFrame({'Bar_Start':stamp-pd.Timedelta(minutes=5) if convention=='bar_close' else stamp,'Source_Timestamp':stamp,'Source_File':str(p),'Source_Row':np.arange(len(df))})
        for n in ['Open','High','Low','Close','Volume']:
            aliases=[n,f'F1M_{n}',f'VN30F1M_{n}',f'VN30_{n}',f'Spot_{n}',f'{n}_price']+(['vol','total_volume'] if n=='Volume' else [])
            c=choose(aliases,required=n in ['Open','Close']); d[n]=pd.to_numeric(df[c],errors='coerce') if c else np.nan
        contract=choose(['contract','contract_code','F1M_Contract','symbol','ticker'],required=False)
        if kind=='futures': d['Contract']=df[contract].astype('string').str.strip().replace('',pd.NA) if contract else pd.Series(pd.NA,index=d.index,dtype='string')
        def audit(mask,action):
            if np.any(mask):
                a=d.loc[mask].copy(); a['kind']=kind; a['action']=action; PRICE_AUDIT.append(a)
        # No interpolation, no timestamp rounding, no invented entry/exit prices.
        badtime=stamp.isna()|d.Bar_Start.dt.second.ne(0)|d.Bar_Start.dt.microsecond.ne(0)|d.Bar_Start.dt.nanosecond.ne(0)|d.Bar_Start.dt.minute.mod(5).ne(0)
        badprice=~np.isfinite(d[['Open','Close']]).all(axis=1)|d[['Open','Close']].le(0).any(axis=1)
        drop=badtime|badprice; audit(drop,'quarantine_invalid_time_or_open_close'); d=d.loc[~drop].copy()
        if kind=='spot':
            # Observed DNSE ATC pattern: O=H=L, 14:45 label, C differs. Only reconstruct minimum bounds, never close or volume.
            h,l,o,c=(d[x] for x in ['High','Low','Open','Close'])
            geom=(h<np.maximum(o,c))|(l>np.minimum(o,c))|(h<l)
            atc=geom&d.Source_Timestamp.dt.hour.eq(14)&d.Source_Timestamp.dt.minute.eq(45)&np.isclose(h,o,rtol=0,atol=1e-8)&np.isclose(l,o,rtol=0,atol=1e-8)
            # Tiny floating/rounding inconsistencies only (0.01 index point).
            tiny=geom&np.isfinite(h)&np.isfinite(l)&(h>0)&(l>0)&(np.maximum(o,c)-h<=.01000001)&(l-np.minimum(o,c)<=.01000001)&(l-h<=.01000001)
            fix=atc|tiny; audit(fix,'normalize_atc_or_rounding_bounds')
            if fix.any():
                oc=d.loc[fix,['Open','High','Low','Close']].copy(); d.loc[fix,'High']=oc.max(axis=1); d.loc[fix,'Low']=oc.min(axis=1)
            invalid_bounds=(~np.isfinite(d.High))|(~np.isfinite(d.Low))|(d.High<=0)|(d.Low<=0)|(d.High<d[['Open','Close','Low']].max(axis=1))|(d.Low>d[['Open','Close','High']].min(axis=1))
            audit(invalid_bounds,'mask_unreliable_high_low_keep_open_close'); d.loc[invalid_bounds,['High','Low']]=np.nan
            invalid_vol=(~np.isfinite(d.Volume))|(d.Volume<0); audit(invalid_vol,'mask_invalid_volume'); d.loc[invalid_vol,'Volume']=np.nan
            print(f'{p.name}: ATC/rounding normalized={int(fix.sum())}, H/L masked={int(invalid_bounds.sum())}, volume masked={int(invalid_vol.sum())}')
        out.append(d); print(kind,p.name,'retained',len(d),'quarantined',int(drop.sum()),d.Bar_Start.min(),d.Bar_Start.max())
    if not out: raise ValueError(f'{kind}: no input file')
    d=pd.concat(out,ignore_index=True).sort_values(['Bar_Start','Source_File','Source_Row'],kind='stable')
    val_cols=['Open','Close','High','Low','Volume'] if kind=='spot' else ['Open','Close','Contract']
    dup=d[d.Bar_Start.duplicated(False)]
    if not dup.empty:
        # Same timestamp with mutually inconsistent values: exclude that timestamp only, not the whole dataset.
        conflicting=dup.groupby('Bar_Start')[val_cols].nunique(dropna=True).gt(1).any(axis=1)
        conflict=d.Bar_Start.isin(conflicting[conflicting].index)
        if conflict.any():
            a=d.loc[conflict].copy(); a['kind']=kind; a['action']='quarantine_conflicting_price_overlap'; PRICE_AUDIT.append(a); d=d.loc[~conflict].copy()
        # Compatible duplicates: choose a complete original row, no blending of separate price versions.
        d['_completeness']=d[val_cols].notna().sum(axis=1)
        d=d.sort_values(['Bar_Start','_completeness','Source_File','Source_Row'],kind='stable')
        d=d.drop_duplicates('Bar_Start',keep='last').drop(columns='_completeness')
        print(kind,'conflicting timestamps quarantined:',int(conflicting.sum()),'duplicate input rows:',len(dup))
    if d.empty: raise ValueError(f'{kind}: no usable price bars')
    return d.sort_values('Bar_Start').reset_index(drop=True)
def build_all_samples(spot,fut,lookback):
    n=len(spot); ts=spot.Bar_Start.to_numpy(dtype='datetime64[ns]'); days=spot.TradeDate.to_numpy(dtype='datetime64[ns]'); close=spot.Close.to_numpy(float)
    mins=(spot.Bar_Start.dt.hour*60+spot.Bar_Start.dt.minute).to_numpy()
    gap=np.diff(ts)/np.timedelta64(1,'m'); same=days[1:]==days[:-1]
    if n<lookback+max(HORIZONS.values()): raise ValueError('Not enough price rows for lookback and horizons')
    if (gap<=0).any(): raise ValueError('Spot timestamps must be sorted and unique')
    srcmin=(spot.Source_Timestamp.dt.hour*60+spot.Source_Timestamp.dt.minute).to_numpy() if "Source_Timestamp" in spot else mins
    prev,next_=srcmin[:-1],srcmin[1:]
    ato=same&(((prev==540)&(next_==555)&(gap==15))|((prev==545)&(next_==560)&(gap==15)))
    lunch=same&np.isin(prev,[685,690])&np.isin(next_,[780,785])&np.isin(gap,[90,95,100])
    atc=same&np.isin(prev,[865,870])&(next_==885)&np.isin(gap,[15,20])
    scheduled=(~same)|ato|lunch|atc|(gap==5)
    # Historical sequence = 200 observed bars. Allow small documented data gaps, not synthetic candles.
    unexpected=~scheduled
    missing=np.where(unexpected,np.maximum(0,gap//5-1),0).astype(np.int64)
    severe=unexpected&(gap>MAX_UNEXPECTED_HISTORY_GAP_MIN)
    missprefix=np.r_[0,np.cumsum(np.r_[0,missing],dtype=np.int64)]
    bad=np.r_[0,np.cumsum(np.r_[False,severe],dtype=np.int64)]
    gap_audit=pd.DataFrame({'Previous_Time':pd.to_datetime(ts[:-1]),'Next_Time':pd.to_datetime(ts[1:]),'Gap_Minutes':gap,'estimated_missing_bars':missing,'severe':severe})
    write_csv(gap_audit.loc[unexpected],ROOT_OUT/'unexpected_history_gaps.csv')
    print('History gaps: ATO',int(ato.sum()),'Lunch',int(lunch.sum()),'ATC',int(atc.sum()),'unexpected',int(unexpected.sum()),'severe',int(severe.sum()))
    # Require every intermediate target bar to be present and 5m contiguous.
    strictbad=np.r_[0,np.cumsum(np.r_[False,gap!=5])]
    pos=pd.DatetimeIndex(fut.Bar_Start).get_indexer(pd.DatetimeIndex(spot.Bar_Start))
    fc=fut.Contract.fillna('__UNKNOWN__').astype(str).to_numpy(); fchange=np.r_[0,np.cumsum(np.r_[False,fc[1:]!=fc[:-1]])]
    fop=fut.Open.to_numpy(float); fcl=fut.Close.to_numpy(float)
    out={}; sample_audit=[]
    def mm(x): return int(x[:2])*60+int(x[3:])
    for h,steps in HORIZONS.items():
        a=np.arange(lookback-1,n-steps,dtype=int); t=a+steps; s=a-lookback+1; e=a+1
        hist=((bad[a+1]-bad[s+1])==0)&((missprefix[a+1]-missprefix[s+1])<=MAX_HISTORY_MISSING_BARS)
        target=(days[a]==days[t])&((ts[t]-ts[a])/np.timedelta64(1,'m')==steps*5)&((strictbad[t+1]-strictbad[a+1])==0)
        initial=len(a)
        session=np.zeros(len(a),bool)
        for st,en in SESSIONS: session|=(mins[e]>=mm(st))&(mins[e]+steps*5<=mm(en))
        valid=hist&target&session
        rec=dict(horizon=h,initial=initial,history_ok=int(hist.sum()),target_session_ok=int(valid.sum()))
        a=a[valid]; t=a+steps; e=a+1
        pe,px=pos[e],pos[t]
        ok=(pe>=0)&(px>=0)&(px-pe==steps-1)
        a,t,e,pe,px=(x[ok] for x in (a,t,e,pe,px))
        rec['futures_aligned']=len(a)
        # Consecutive Futures bars span same elapsed time, with no contract switch.
        ok=(fchange[px+1]-fchange[pe+1])==0
        a,t,e,pe,px=(x[ok] for x in (a,t,e,pe,px))
        m=pd.DataFrame({'Anchor_Index':a,'Anchor_Date':pd.to_datetime(ts[a]),'Decision_Time':pd.to_datetime(ts[e]),'Target_Date':pd.to_datetime(ts[t])+pd.Timedelta(minutes=5),'Anchor_Close':close[a],'Target_Close':close[t],'F1M_Entry_Open':fop[pe],'F1M_Exit_Close':fcl[px],'Contract':fc[pe]})
        ref_pos=pos[a]
        ref=np.where(ref_pos>=0,fcl[np.maximum(ref_pos,0)],np.nan)
        m['F1M_Ref_Close']=ref
        # No contract switch from completed reference to actual entry if codes exist.
        good=(ref_pos>=0)&np.isfinite(ref)&(ref>0)&(fc[np.maximum(ref_pos,0)]==fc[pe])
        m=m.loc[good].reset_index(drop=True); a=a[good]
        m['Actual_Spot_Log_Return']=np.log(m.Target_Close/m.Anchor_Close)
        m['Actual_F1M_Log_Return']=np.log(m.F1M_Exit_Close/m.F1M_Entry_Open)
        if m.empty: raise ValueError(f'{h}: no aligned windows; inspect session and timestamps')
        assert (m.Target_Date-m.Decision_Time==pd.Timedelta(minutes=steps*5)).all()
        assert m.Decision_Time.equals(spot.Decision_Time.iloc[a].reset_index(drop=True))
        out[h]=m.reset_index(drop=True); rec['final_samples']=len(m); sample_audit.append(rec)
    write_csv(pd.DataFrame(sample_audit),ROOT_OUT/'sample_filtering_audit.csv'); display(pd.DataFrame(sample_audit))
    return out

EPS=1e-12

OLD_FEATURES=['RET_1','OPEN_GAP','BODY_PCT','RANGE_PCT','CLOSE_LOCATION','LOG_VOLUME','VOL_CHANGE','TOD_SIN','TOD_COS','DOW_SIN','DOW_COS','MKT_MOM_20D','MKT_VOL_20D','MKT_MA20_GAP','MKT_DD_60D','BB_pctB_20','Volume_Z_20','ROC_6','sentiment_surprise']

def safe_div(a,b): return a/b.replace(0,np.nan) if isinstance(b,pd.Series) else a/np.where(b==0,np.nan,b)

def build_market_features(p):
    f=pd.DataFrame(index=p.index); meta={}
    def add(n,x,g,formula,source='reconstructed candidate'):
        f[n]=x; meta[n]={'feature':n,'group':g,'formula':formula,'reference':source,'old_candidate':n in OLD_FEATURES}
    o,h,l,c,v=[p[k].astype(float) for k in ['Open','High','Low','Close','Volume']]; logc=np.log(c); r=logc.diff(); lv=np.log1p(v)
    tech='technical'; ctx='context'
    add('RET_1',r,tech,'log(C_t/C_t-1)')
    add('OPEN_GAP',np.log(o/c.shift()),tech,'log(O_t/C_t-1)')
    add('BODY_PCT',safe_div(c-o,o),tech,'(C-O)/O')
    add('RANGE_PCT',safe_div(h-l,o),tech,'(H-L)/O')
    add('CLOSE_LOCATION',safe_div(c-l,h-l),tech,'(C-L)/(H-L)')
    add('LOG_VOLUME',lv,tech,'log(1+V)')
    add('VOL_CHANGE',lv.diff(),tech,'log(1+V_t)-log(1+V_t-1)')
    tm=p.Decision_Time.dt.hour*60+p.Decision_Time.dt.minute; dow=p.Decision_Time.dt.dayofweek
    add('TOD_SIN',np.sin(2*np.pi*tm/1440),ctx,'sin(2π clock minutes/1440)')
    add('TOD_COS',np.cos(2*np.pi*tm/1440),ctx,'cos(2π clock minutes/1440)')
    add('DOW_SIN',np.sin(2*np.pi*dow/5),ctx,'sin(2π weekday/5)')
    add('DOW_COS',np.cos(2*np.pi*dow/5),ctx,'cos(2π weekday/5)')
    daily=p.groupby('TradeDate',sort=True).Close.last(); dc=np.log(daily); d_ret=dc.diff()
    daily_feat={'MKT_MOM_20D':dc.diff(20),'MKT_VOL_20D':d_ret.rolling(20).std(ddof=0),'MKT_MA20_GAP':daily/daily.rolling(20).mean()-1,'MKT_DD_60D':daily/daily.rolling(60).max()-1}
    forms={'MKT_MOM_20D':'log(Dclose/Dclose[-20]), shifted 1 day','MKT_VOL_20D':'std of daily log returns over 20d, shifted 1 day','MKT_MA20_GAP':'daily C/MA20-1, shifted 1 day','MKT_DD_60D':'daily C/rolling max60-1, shifted 1 day'}
    for name,x in daily_feat.items(): add(name,p.TradeDate.map(x.shift(1)),ctx,forms[name])
    prev=p.TradeDate.map(daily.shift(1))
    # 09:15–09:45 completed first 30 min, only available at/after its close.
    first=p[(p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute).eq(9*60+40)].groupby('TradeDate').Close.last()
    first_return=np.log(p.TradeDate.map(first)/prev).where(tm>=9*60+45)
    # Mask if any of the six first-30m bars missing.
    first_mask=(p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute).between(9*60+15,9*60+40)
    count=p[first_mask].groupby('TradeDate').size()
    add('MKT_OPEN30',first_return.where(p.TradeDate.map(count).eq(6)),ctx,'log(first 30m close/previous day close), visible >=09:45','Gao et al. (2018), adapted')
    add('MKT_INTRADAY_RET',np.log(c/prev),ctx,'log(current C/prior day close)','Gao et al. (2018), adapted')
    for n in [3,6,12,24]:
        add(f'ROC_{n}',c/c.shift(n)-1,tech,f'C/C[-{n}]-1','Gu et al. (2020); momentum family')
        add(f'RV_{n}',r.rolling(n).std(ddof=0),tech,f'std(log returns,{n} bars)','volatility family')
    for n in [10,20,60]:
        ma=c.rolling(n).mean(); sd=c.rolling(n).std(ddof=0)
        add(f'MA_GAP_{n}',c/ma-1,tech,f'C/SMA{n}-1','Brock et al. (1992), adapted')
        add(f'BB_pctB_{n}',safe_div(c-(ma-2*sd),4*sd),tech,f'(C-(SMA{n}-2σ))/(4σ)','Bollinger %B candidate')
        add(f'BB_WIDTH_{n}',safe_div(4*sd,ma),tech,f'4σ/SMA{n}','volatility family')
        hi=h.shift(1).rolling(n).max(); lo=l.shift(1).rolling(n).min()
        add(f'CHANNEL_{n}',safe_div(c-lo,hi-lo),tech,f'(C-prior min L{n})/(prior max H{n}-prior min L{n})','Brock et al. (1992), adapted')
        add(f'Volume_Z_{n}',safe_div(v-v.rolling(n).mean(),v.rolling(n).std(ddof=0)),tech,f'(V-mean(V,{n}))/std(V,{n})','liquidity/activity proxy')
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    add('ATR_PCT_14',tr.rolling(14).mean()/c,tech,'mean(true range,14)/C')
    gk=(.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(c/o)**2).clip(lower=0)
    for n in [12,24]: add(f'GK_VOL_{n}',np.sqrt(gk.rolling(n).mean()),tech,f'sqrt(mean(GK OHLC variance,{n}))','Garman & Klass (1980), adapted')
    diff=c.diff(); gain=diff.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-diff.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    add('RSI_14',100*safe_div(gain,gain+loss),tech,'100*Wilder gain/(gain+loss)')
    macd=c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    add('MACD_PCT',macd/c,tech,'(EMA12-EMA26)/C')
    add('MACD_HIST_PCT',(macd-macd.ewm(span=9,adjust=False,min_periods=9).mean())/c,tech,'MACD histogram/C')
    vol_ratio=safe_div(v,v.shift(1).rolling(20).median())
    add('REL_VOLUME_20',vol_ratio,tech,'V/median(previous 20 V)','Gu et al. (2020), activity proxy')
    add('IMPACT_PROXY_20',safe_div(r.abs(),vol_ratio).rolling(20).mean(),tech,'mean(|return|/relative volume,20); not true Amihud','Amihud (2002), inspired proxy only')
    slot=p.Bar_Start.dt.hour*60+p.Bar_Start.dt.minute
    slot_mu=lv.groupby(slot).transform(lambda s:s.shift().rolling(20,min_periods=10).mean())
    slot_sd=lv.groupby(slot).transform(lambda s:s.shift().rolling(20,min_periods=10).std(ddof=0))
    add('SLOT_VOLUME_Z',safe_div(lv-slot_mu,slot_sd),tech,'same time slot log-volume z vs prior 20 observations','intraday seasonality proxy')
    return f.replace([np.inf,-np.inf],np.nan),meta

def add_extended_features(p, q, f, spec):
    def add(name, x, group, formula, ref):
        f[name] = pd.Series(x,index=p.index).replace([np.inf,-np.inf],np.nan)
        spec[name] = dict(feature=name,group=group,formula=formula,reference=ref,old_candidate=name in OLD_FEATURES)
    c,o,h,l,v=(p[k].astype(float) for k in ['Close','Open','High','Low','Volume'])
    r=np.log(c).diff(); logc=np.log(c)
    momref='Gu, Kelly & Xiu (2020), RFS; intraday adaptation'
    volref='Garman & Klass (1980), Journal of Business; OHLC volatility family'
    trendref='Brock, Lakonishok & LeBaron (1992), Journal of Finance; intraday adaptation'
    add('ROC_2',logc.diff(2),'technical','log(C/C[-2])',momref)
    add('ROC_ACCEL_3',logc.diff(3).diff(3),'technical','change of 3-bar log momentum',momref)
    add('REVERSAL_Z_12',safe_div(r,r.shift(1).rolling(12).std(ddof=0)),'technical','last log return / past 12-bar volatility',momref)
    add('PARKINSON_VOL_12',np.sqrt((np.log(h/l)**2).rolling(12).mean()/(4*np.log(2))),'technical','sqrt(mean(log(H/L)^2)/(4 log(2)))','Parkinson (1980), Journal of Business; intraday adaptation')
    add('RV_RATIO_6_48',safe_div(r.rolling(6).std(ddof=0),r.rolling(48).std(ddof=0)),'technical','6/48-bar realized-volatility ratio',volref)
    add('EFFICIENCY_12',safe_div(logc.diff(12).abs(),r.abs().rolling(12).sum()),'technical','absolute 12-bar net move / sum absolute returns',trendref)
    add('WICK_IMBALANCE',safe_div((np.minimum(o,c)-l)-(h-np.maximum(o,c)),h-l),'technical','(lower wick - upper wick)/(H-L); candle proxy',momref)
    add('SIGNED_VOLUME_12',safe_div((np.sign(r)*v).rolling(12).sum(),v.rolling(12).sum()),'technical','sum(sign(close return)*volume)/sum(volume); not order flow',momref)
    add('VOLUME_PRICE_CORR_24',r.rolling(24).corr(np.log1p(v).diff()),'technical','rolling correlation of returns and log-volume change',momref)
    add('RS_VOL_12',np.sqrt((np.log(h/c)*np.log(h/o)+np.log(l/c)*np.log(l/o)).clip(lower=0).rolling(12).mean()),'technical','Rogers-Satchell OHLC volatility','Rogers & Satchell (1991), Annals of Applied Probability; adapted')
    # Futures features available at the SAME completed bar timestamp as Spot, not the next execution bar.
    # Exact matching only. Roll-sensitive differencing uses observed same-day contiguous bars and same contract.
    qq=q.set_index('Bar_Start').reindex(pd.DatetimeIndex(p.Bar_Start)).reset_index(drop=True)
    fc=qq.Close.where(qq.Close>0); fo=qq.Open.where(qq.Open>0); fh=qq.High.where(qq.High>0); fl=qq.Low.where(qq.Low>0); fv=qq.Volume.where(qq.Volume>=0)
    good=(fh>=pd.concat([fo,fc,fl],axis=1).max(axis=1))&(fl<=pd.concat([fo,fc,fh],axis=1).min(axis=1)); fh=fh.where(good); fl=fl.where(good)
    con=qq.Contract.fillna('__UNKNOWN__').astype(str); continuity=p.Bar_Start.diff().eq(pd.Timedelta(minutes=5)) & con.eq(con.shift()) & fc.notna() & fc.shift().notna()
    segment=(~continuity).cumsum()
    fr=np.log(fc).groupby(segment).diff(); basis=np.log(fc/c)
    add('FUT_RET_1',fr,'technical','log(Fclose/Fclose[-1]), same contiguous contract segment',momref)
    add('FUT_ROC_3',np.log(fc).groupby(segment).diff(3),'technical','log(Fclose/Fclose[-3]), same segment',momref)
    add('FUT_OC_RET',np.log(fc/fo),'technical','log(completed Futures C/O)',momref)
    add('FUT_CLOSE_LOCATION',safe_div(fc-fl,fh-fl),'technical','(Fclose-Flow)/(Fhigh-Flow), valid bounds only',momref)
    add('FUT_REL_VOLUME_20',safe_div(fv,fv.shift(1).rolling(20).median()),'technical','Fvolume / median of preceding 20 observations',momref)
    add('FUT_RV_12',fr.rolling(12,min_periods=6).std(ddof=0),'technical','12-bar completed Futures return volatility',volref)
    add('BASIS_PCT',basis,'context','log(completed Futures C / Spot C)','Futures-Spot relative pricing; proposed candidate')
    add('BASIS_CHANGE',basis.groupby(segment).diff(),'technical','change in log basis within contiguous segment','Futures-Spot relative pricing; proposed candidate')
    add('BASIS_Z_20',safe_div(basis-basis.rolling(20).mean(),basis.rolling(20).std(ddof=0)),'context','20 observed-bar log-basis z-score; front-month proxy','Futures-Spot relative pricing; proposed candidate')
    add('SPOT_FUT_RETURN_GAP',fr-r,'technical','completed same-bar Futures minus Spot return','Futures-Spot relative pricing; proposed candidate')
    # Mark source boundary uncertainties in reports rather than create synthetic prices.
    print('Completed futures history aligned:',int(fc.notna().sum()),'/',len(fc))
    return f,spec

VN_REF='Truong (2023), Journal of Economics-Law and Banking, doi:10.59276/TCKHDT.2023.05.2537'

ICHI_REF='Che-Ngoc et al. (2023), Computational Economics, doi:10.1007/s10614-022-10319-6'

VN_LSTM_REF='Phuoc et al. (2024), HSS Communications, doi:10.1057/s41599-024-02807-x'

def add_classical_indicators(p,f,spec):
    h,l,c,v=(p[x].astype(float) for x in ['High','Low','Close','Volume'])
    def add(n,x,formula,ref):
        f[n]=x.replace([np.inf,-np.inf],np.nan)
        spec[n]=dict(feature=n,group='technical',formula=formula,reference=ref,old_candidate=False)
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    tenkan,kijun=mid(9),mid(26)
    span_a=(tenkan+kijun)/2; span_b=mid(52)
    # Cloud displayed at t was computed 26 OBSERVED bars earlier. No future shift.
    ca,cb=span_a.shift(26),span_b.shift(26)
    add('ICHI_TK_SPREAD',(tenkan-kijun)/c,'(Tenkan9-Kijun26)/C',ICHI_REF)
    add('ICHI_KIJUN_GAP',c/kijun-1,'C/Kijun26-1',ICHI_REF)
    add('ICHI_CLOUD_GAP',c/((ca+cb)/2)-1,'C / mean(SpanA[t-26],SpanB[t-26]) - 1',ICHI_REF)
    add('ICHI_CLOUD_WIDTH',(ca-cb)/c,'(SpanA[t-26]-SpanB[t-26])/C',ICHI_REF)
    lo=l.rolling(14).min(); hi=h.rolling(14).max()
    k=100*safe_div(c-lo,hi-lo)
    add('STOCH_K_14',k,'100*(C-LL14)/(HH14-LL14)',VN_REF)
    add('STOCH_D_3',k.rolling(3).mean(),'SMA3(StochK14)',VN_REF)
    up=h.diff(); dn=-l.diff(); plus=up.where((up>dn)&(up>0),0).where(up.notna()&dn.notna()); minus=dn.where((dn>up)&(dn>0),0).where(up.notna()&dn.notna())
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    pdi=100*safe_div(plus.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),atr)
    mdi=100*safe_div(minus.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),atr)
    dx=100*safe_div((pdi-mdi).abs(),pdi+mdi)
    add('ADX_14',dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean(),'Wilder EWM14 of DX14',VN_REF)
    add('DI_SPREAD_14',(pdi-mdi)/100,'(+DI14 - -DI14)/100',VN_REF)
    add('OBV_FLOW_20',safe_div((np.sign(c.diff())*v).rolling(20).sum(),v.rolling(20).sum()),'20-bar signed OBV change / total volume',VN_LSTM_REF+'; OBV-style extension')
    add('EMA_GAP_20',c/c.ewm(span=20,adjust=False,min_periods=20).mean()-1,'C/EMA20-1',VN_LSTM_REF)
    return f,spec

class BiLSTM(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__()
        self.rnn=nn.LSTM(n_features,hidden_dim,num_layers=layers,dropout=dropout if layers>1 else 0.,batch_first=True,bidirectional=True)
        self.norm=nn.LayerNorm(2*hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(2*hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        _,(h,_)=self.rnn(x)
        return self.head(self.norm(torch.cat((h[-2],h[-1]),dim=-1)))

class Transformer(nn.Module):
    # Temporal-token Transformer encoder, not iTransformer or TFT. All tokens are historical.
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__()
        self.emb=nn.Linear(n_features,hidden_dim)
        self.pos=nn.Parameter(torch.randn(1,lookback,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(2*hidden_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        z=self.norm(self.encoder(self.emb(x)+self.pos[:,:x.shape[1]]))
        return self.head(torch.cat((z[:,-1],z.mean(1)),dim=-1))

class PatchTST(nn.Module):
    # PatchTST-inspired shared channel-independent encoder; joint readout across features.
    # Not an exact replication of the official long-term benchmark architecture.
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4):
        super().__init__(); self.patch=patch; self.stride=stride
        self.npatch=1+(lookback-patch)//stride
        if self.npatch<1: raise ValueError('Patch must fit lookback')
        self.embed=nn.Linear(patch,hidden_dim); self.pos=nn.Parameter(torch.randn(1,self.npatch,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False); self.norm=nn.LayerNorm(hidden_dim)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(n_features*hidden_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        b,l,f=x.shape; keep=self.patch+(self.npatch-1)*self.stride
        p=x[:,-keep:,:].transpose(1,2).unfold(-1,self.patch,self.stride).contiguous().reshape(b*f,self.npatch,self.patch)
        z=self.norm(self.encoder(self.embed(p)+self.pos))
        return self.head(z[:,-1,:].reshape(b,-1))
# Four default families + two optional families. BiLSTM is byte-for-byte V8 architecture.
class ConvGRU(nn.Module):
    """Custom causal dilated convolution + GRU + gated temporal pooling, not a published replication."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.embed=nn.Linear(n_features,hidden_dim); self.blocks=nn.ModuleList()
        for i in range(layers):
            d=2**i; self.blocks.append(nn.Sequential(nn.Conv1d(hidden_dim,hidden_dim,kernel,dilation=d,padding=d*(kernel-1)),nn.GELU(),nn.Dropout(dropout)))
        self.gru=nn.GRU(hidden_dim,hidden_dim,batch_first=True); self.att=nn.Linear(hidden_dim,1)
        self.head=nn.Sequential(nn.LayerNorm(hidden_dim*2),nn.Linear(hidden_dim*2,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x):
        z=self.embed(x).transpose(1,2); n=z.shape[-1]
        for block in self.blocks: z=z+block(z)[...,:n]
        q,_=self.gru(z.transpose(1,2)); a=torch.softmax(self.att(q),dim=1)
        return self.head(torch.cat([q[:,-1],(q*a).sum(1)],dim=-1))

class iTransformer(nn.Module):
    """iTransformer-inspired: feature tokens, attention across variates, joint readout."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.embed=nn.Linear(lookback,hidden_dim); self.var=nn.Parameter(torch.randn(1,n_features,hidden_dim)*.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*2,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(n_features*hidden_dim),nn.Linear(n_features*hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,output_dim))
    def forward(self,x): return self.head(self.encoder(self.embed(x.transpose(1,2))+self.var).flatten(1))

class TiDE(nn.Module):
    """TiDE-inspired residual dense encoder with linear skip; no future covariates."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,heads=4,patch=8,stride=4,kernel=3):
        super().__init__(); self.temporal=nn.Linear(lookback,hidden_dim); self.inp=nn.Linear(n_features*hidden_dim,hidden_dim)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,hidden_dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim*2,hidden_dim)) for _ in range(layers)])
        self.head=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,output_dim)); self.skip=nn.Linear(n_features*lookback,output_dim)
    def forward(self,x):
        z=self.inp(self.temporal(x.transpose(1,2)).flatten(1))
        for block in self.blocks: z=z+block(z)
        return self.head(z)+self.skip(x.flatten(1))

CLASSES={c.__name__:c for c in (BiLSTM,ConvGRU,iTransformer,TiDE,Transformer,PatchTST)}

FEE_PER_SIDE=(HNX_FEE+CLEAR_FEE+BROKER_FEE)*(1+FEE_VAT)

COST_CONFIG=dict(capital=CAPITAL,multiplier=MULTIPLIER,tick=TICK,hnx_fee=HNX_FEE,clearing_fee=CLEAR_FEE,broker_fee=BROKER_FEE,fee_vat=FEE_VAT,pit_rate=PIT_RATE,vsdc_im=VSDC_IM,broker_margin=BROKER_MARGIN,slippage_ticks=SLIPPAGE_TICKS,contract_cap=CONTRACT_CAP,margin_allocation=MARGIN_ALLOCATION,monthly_collateral_fee=MONTHLY_COLLATERAL_FEE)

FLAT_POLICY=dict(name='HOLD_only',kind='flat',family='hold')


def jsonable(x):
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,np.generic): return jsonable(x.item())
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,(Path,pd.Timestamp)): return str(x)
    return x

def save_json(x,p):
    p=Path(p); tmp=Path(str(p)+'.tmp'); tmp.write_text(json.dumps(jsonable(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def atomic_joblib(x,p):
    p=Path(p); tmp=Path(str(p)+'.tmp'); joblib.dump(x,tmp,compress=3); os.replace(tmp,p)

def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    if isinstance(x,dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu_tree(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu_tree(v) for v in x)
    return copy.deepcopy(x)

def make_forecast_df(m,pred):
    pred=np.asarray(pred,dtype=np.float64) # preserve exact thresholds through round-trip CSV
    p=m.reset_index(drop=True).copy(); p['Predicted_Spot_Log_Return']=pred[:,0]; p['Direct_F1M_Log_Return']=pred[:,1]
    p['Predicted_Spot_Close']=p.Anchor_Close*np.exp(p.Predicted_Spot_Log_Return)
    p['Predicted_F1M_Log_Return']=p.Direct_F1M_Log_Return; p['Predicted_F1M_Exit_Close']=p.F1M_Entry_Open*np.exp(p.Predicted_F1M_Log_Return)
    return p

def apply_route(p,route,coef):
    z=p.copy()
    if route=='spot_linear': z['Predicted_F1M_Log_Return']=coef['intercept']+coef['slope']*z.Predicted_Spot_Log_Return
    elif route=='direct': z['Predicted_F1M_Log_Return']=z.Direct_F1M_Log_Return
    else: raise ValueError('Invalid prediction route')
    z['Predicted_F1M_Exit_Close']=z.F1M_Entry_Open*np.exp(z.Predicted_F1M_Log_Return)
    return z


class MixerBlock(nn.Module):
    def __init__(self, length, features, hidden, dropout):
        super().__init__()
        self.tnorm=nn.LayerNorm(features); self.fnorm=nn.LayerNorm(features)
        self.time=nn.Sequential(nn.Linear(length,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,length))
        self.feature=nn.Sequential(nn.Linear(features,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,features))
    def forward(self,x):
        x=x+self.time(self.tnorm(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.fnorm(x))

class TSMixer(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,**kw):
        super().__init__(); self.blocks=nn.Sequential(*[MixerBlock(lookback,n_features,hidden_dim,dropout) for _ in range(layers)])
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(lookback*n_features,output_dim))
    def forward(self,x): return self.head(self.blocks(x))

class DLinear(nn.Module):
    def __init__(self,n_features,hidden_dim=64,layers=1,dropout=.1,lookback=48,output_dim=2,kernel=5,**kw):
        super().__init__(); self.kernel=kernel if kernel%2 else kernel+1
        self.trend=nn.Linear(lookback*n_features,output_dim); self.seasonal=nn.Linear(lookback*n_features,output_dim)
    def forward(self,x):
        z=x.transpose(1,2); pad=self.kernel//2
        trend=NF.avg_pool1d(NF.pad(z,(pad,pad),mode='replicate'),self.kernel,stride=1).transpose(1,2)
        return self.trend(trend.flatten(1))+self.seasonal((x-trend).flatten(1))

class CausalTCN(nn.Module):
    """Lightweight modern depthwise temporal convolution + pointwise feature mixing."""
    def __init__(self,n_features,hidden_dim=64,layers=2,dropout=.1,lookback=48,output_dim=2,kernel=5,**kw):
        super().__init__(); self.embed=nn.Linear(n_features,hidden_dim); self.blocks=nn.ModuleList(); self.pads=[]
        for i in range(layers):
            d=2**i; self.pads.append(d*(kernel-1)); self.blocks.append(nn.Sequential(nn.Conv1d(hidden_dim,hidden_dim,kernel,dilation=d,groups=hidden_dim),nn.GELU(),nn.Conv1d(hidden_dim,hidden_dim*2,1),nn.GELU(),nn.Dropout(dropout),nn.Conv1d(hidden_dim*2,hidden_dim,1)))
        self.head=nn.Sequential(nn.LayerNorm(2*hidden_dim),nn.Linear(2*hidden_dim,output_dim))
    def forward(self,x):
        z=self.embed(x).transpose(1,2)
        for block,pad in zip(self.blocks,self.pads): z=z+block(NF.pad(z,(pad,0)))
        return self.head(torch.cat([z[:,:,-1],z.mean(-1)],dim=1))
CLASSES.update({c.__name__:c for c in (TSMixer,DLinear,CausalTCN)})

def local_now(): return pd.Timestamp.now(tz=TZ).tz_localize(None)
def utc_now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return sha256_file(p)
def hashes(paths): return {str(Path(p).resolve()):sha(p) for p in paths}
def assert_hashes(hh):
    for p,v in hh.items():
        if not Path(p).is_file() or sha(p)!=v: raise RuntimeError(f'File changed or missing: {p}')
def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed)
    else: torch.set_num_threads(min(4,os.cpu_count() or 1))
    # Not a claim of bitwise identical GPU retraining. The checkpoint itself is frozen.
    if DEVICE.type=='cuda': torch.backends.cudnn.benchmark=False

def read_prices(paths,start,end,bar_convention):
    global PRICE_AUDIT
    PRICE_AUDIT=[]; spot=load_ohlcv([Path(paths[0])],'spot',bar_convention); fut=load_ohlcv([Path(paths[1])],'futures',bar_convention)
    for df in [spot,fut]:
        if (df.Bar_Start>=end).any() or (start is not None and (df.Bar_Start<start).any()): raise ValueError('Price file contains timestamps outside declared interval; use separate CSVs.')
    spot['Decision_Time']=spot.Bar_Start+pd.Timedelta(minutes=5); spot['TradeDate']=spot.Bar_Start.dt.normalize()
    return spot,fut

class TradeData:
    def __init__(self,p,schedule='fixed',horizon=None):
        p=p.sort_values('Decision_Time',kind='stable').reset_index(drop=True)
        if horizon is None: horizon=int((p.Target_Date.iloc[0]-p.Decision_Time.iloc[0]).total_seconds()/60)
        if schedule=='fixed':
            mins=p.Decision_Time.dt.hour*60+p.Decision_Time.dt.minute
            mask=np.zeros(len(p),bool)
            for st,en in SESSIONS:
                a=int(st[:2])*60+int(st[3:]); b=int(en[:2])*60+int(en[3:]); mask|=((mins>=a)&(mins+horizon<=b)&((mins-a)%horizon==0)).to_numpy()
            p=p.loc[mask].reset_index(drop=True)
        if p.empty: raise ValueError('No valid strategy slots')
        self.p=p; self.schedule=schedule; self.op=p.F1M_Ref_Close.to_numpy(float); self.entry=p.F1M_Entry_Open.to_numpy(float); self.cl=p.F1M_Exit_Close.to_numpy(float)
        self.fs=p.Predicted_F1M_Log_Return.to_numpy(float); self.ss=p.Predicted_Spot_Log_Return.to_numpy(float)
        self.move=self.op*np.expm1(self.fs); self.cost=(2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*self.op*MULTIPLIER)/MULTIPLIER+2*SLIPPAGE_TICKS*TICK
        self.dt=p.Decision_Time.to_numpy(dtype='datetime64[ns]'); self.end=p.Target_Date.to_numpy(dtype='datetime64[ns]')
        self.month=p.Decision_Time.dt.strftime('%Y-%m').to_numpy(); self.day,days=pd.factorize(p.Decision_Time.dt.normalize()); self.ndays=len(days)
        if not np.isfinite(np.c_[self.op,self.entry,self.cl,self.fs,self.ss]).all(): raise ValueError('Invalid execution arrays')

def signal_rule(d,pol,resid):
    hi=d.cost+(pol.get('kb',0.)*resid+pol.get('bb',0.))*d.op/1e4; lo=d.cost+(pol.get('ks',0.)*resid+pol.get('bs',0.))*d.op/1e4
    if pol['kind']=='flat': sig=np.zeros(len(d.op),dtype=np.int8)
    elif pol['kind']=='cost': sig=np.where(d.move>hi,1,np.where(d.move< -lo,-1,0))
    elif pol['kind']=='agreement': sig=np.where((d.move>hi)&(d.ss>0),1,np.where((d.move< -lo)&(d.ss<0),-1,0))
    elif pol['kind']=='quantile':
        score=d.ss if pol['score']=='spot' else d.fs; sig=np.where(score>pol['high'],1,np.where(score<pol['low'],-1,0))
        if pol.get('hybrid',False): sig=np.where(((sig==1)&(d.move>hi))|((sig==-1)&(d.move< -lo)),sig,0)
    else: raise ValueError('Unknown policy')
    if pol.get('side')=='long': sig=np.where(sig==1,1,0)
    elif pol.get('side')=='short': sig=np.where(sig==-1,-1,0)
    return sig.astype(np.int8),hi,lo

def backtest(d,pol,resid,slip_ticks=None,detail=False):
    raw,hi,lo=signal_rule(d,pol,resid); n=len(raw); slip=TICK*(SLIPPAGE_TICKS if slip_ticks is None else slip_ticks)
    pos=np.zeros(n,dtype=np.int8); gross=np.zeros(n); fees=np.zeros(n); tax=np.zeros(n); slipfee=np.zeros(n); monthly=np.zeros(n)
    ep=np.full(n,np.nan); xp=ep.copy(); cap=CAPITAL; seen=set(); free=np.datetime64('1678-01-01','ns'); rejected=0; blocked=0
    for i in np.flatnonzero(raw):
        if d.dt[i]<free: blocked+=1; continue
        side=int(raw[i]); entry=d.entry[i]; exit_=d.cl[i]; month=d.month[i]
        reserve=2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*(entry+slip)*MULTIPLIER+2*slip*MULTIPLIER
        if cap<=0 or cap*MARGIN_ALLOCATION-(0. if month in seen else MONTHLY_COLLATERAL_FEE)<(entry+slip)*MULTIPLIER*BROKER_MARGIN+reserve: rejected+=1; continue
        free=d.end[i]; pos[i]=side; ep[i]=entry+side*slip; xp[i]=exit_-side*slip
        gross[i]=side*(exit_-entry)*MULTIPLIER; fees[i]=2*FEE_PER_SIDE; tax[i]=PIT_RATE*VSDC_IM*(ep[i]+xp[i])/2*MULTIPLIER; slipfee[i]=2*slip*MULTIPLIER
        if month not in seen: monthly[i]=MONTHLY_COLLATERAL_FEE; seen.add(month)
        cap+=gross[i]-fees[i]-tax[i]-slipfee[i]-monthly[i]
    cost=fees+tax+slipfee+monthly; net=gross-cost; equity=CAPITAL+np.cumsum(net)
    peak=np.maximum.accumulate(np.r_[CAPITAL,equity])[1:]; dd=100*(equity/peak-1); active=pos!=0; pn=net[active]
    daily=np.bincount(d.day,weights=net,minlength=d.ndays); previous=CAPITAL+np.r_[0.,np.cumsum(daily)[:-1]]
    dret=np.divide(daily,previous,out=np.full_like(daily,np.nan),where=previous>0); good=dret[np.isfinite(dret)]; sd=good.std(ddof=1) if len(good)>1 else 0.
    sharpe=float(good.mean()/sd*np.sqrt(252)) if sd>0 else 0.; gain=pn[pn>0].sum(); loss=-pn[pn<0].sum()
    met=dict(net_pnl_vnd=float(net.sum()),return_pct=float(net.sum()/CAPITAL*100),daily_sharpe=sharpe,max_dd_pct=float(dd.min()),max_dd_vnd=float((peak-equity).max()),trades=int(active.sum()),opportunities=n,days=d.ndays,win_rate=float((pn>0).mean()) if len(pn) else np.nan,profit_factor=float(gain/loss) if loss>0 else (np.inf if gain>0 else np.nan),gross_pnl=float(gross.sum()),total_cost_vnd=float(cost.sum()),fees=float(fees.sum()),tax=float(tax.sum()),slippage=float(slipfee.sum()),collateral=float(monthly.sum()),final_equity=float(equity[-1]),margin_rejected=rejected,overlap_blocked=blocked,avg_net_trade=float(pn.mean()) if len(pn) else np.nan)
    for name,side in [('buy',1),('hold',0),('sell',-1)]:
        met[name]=int((pos==side).sum()); met[name+'_pct']=float(100*(pos==side).mean()); met['raw_'+name]=int((raw==side).sum()); met['raw_'+name+'_pct']=float(100*(raw==side).mean())
    if not detail: return met
    z=d.p.copy(); z['RawSignal']=raw; z['Position']=pos; z['Contracts']=active.astype(int); z['Signal']=pd.Series(pos).map({1:'BUY',0:'HOLD',-1:'SELL'})
    for k,v in dict(EntryFill=ep,ExitFill=xp,ExpectedPoints=d.move,HurdleBuyPoints=hi,HurdleSellPoints=lo,GrossPnL=gross,ServiceFees=fees,PIT=tax,SlippageCost=slipfee,CollateralFee=monthly,TotalCost=cost,NetPnL=net,Equity=equity,DrawdownPct=dd).items(): z[k]=v
    return met,z

def forecast_metrics(p):
    out={}
    for market,act,pred,actual_price,pred_price,ref in [('spot','Actual_Spot_Log_Return','Predicted_Spot_Log_Return','Target_Close','Predicted_Spot_Close','Anchor_Close'),('futures','Actual_F1M_Log_Return','Predicted_F1M_Log_Return','F1M_Exit_Close','Predicted_F1M_Exit_Close','F1M_Entry_Open')]:
        a,b=p[act].to_numpy(),p[pred].to_numpy(); ap,bp=p[actual_price].to_numpy(),p[pred_price].to_numpy(); zero=p[ref].to_numpy(); mae=float(np.mean(np.abs(a-b)))
        out[market]=dict(n=len(a),mae_return_bps=mae*1e4,rmse_return_bps=float(np.sqrt(np.mean((a-b)**2))*1e4),r2_return=float(r2_score(a,b)),direction_accuracy=float((np.sign(a)==np.sign(b)).mean()),mae_price=float(np.abs(ap-bp).mean()),rmse_price=float(np.sqrt(np.mean((ap-bp)**2))),zero_return_mae_price=float(np.abs(ap-zero).mean()),mape_price_pct=float(np.mean(np.abs((ap-bp)/ap))*100),r2_price=float(r2_score(ap,bp)))
    proxy=p.F1M_Ref_Close.to_numpy()*np.exp(p.Predicted_F1M_Log_Return.to_numpy())
    out['futures']['mae_close_proxy_at_decision']=float(np.abs(p.F1M_Exit_Close.to_numpy()-proxy).mean())
    out['futures']['price_metric_note']='mae_price/rmse_price use actual entry conditional reconstruction; close_proxy uses completed reference price only'
    return out

class Prepared:
    def __init__(self,meta,splits,features,profiles):
        self.meta=meta; self.splits=splits; self.profiles=profiles; anc=meta.Anchor_Index.to_numpy(np.int64); tr=splits['Train']
        delta=np.zeros(len(features)+1,dtype=np.int64); np.add.at(delta,anc[tr]-LOOKBACK+1,1); np.add.at(delta,anc[tr]+1,-1)
        rows=np.flatnonzero(np.cumsum(delta[:-1])>0)
        y=meta[['Actual_Spot_Log_Return','Actual_F1M_Log_Return']].to_numpy(float); self.ys=StandardScaler().fit(y[tr]); self.Y=torch.zeros((len(y),2),device=DEVICE); self.Y[torch.as_tensor(tr,device=DEVICE)]=torch.as_tensor(self.ys.transform(y[tr]).astype('float32'),device=DEVICE)
        self.anc=torch.as_tensor(anc,device=DEVICE); self.tr=torch.as_tensor(tr,device=DEVICE); self.prep={}
        for key,ff in profiles.items():
            x=features[ff].to_numpy(float); im=SimpleImputer(strategy='median',keep_empty_features=True).fit(x[rows]); sc=StandardScaler().fit(im.transform(x[rows])); z=sc.transform(im.transform(x)).astype('float32')
            if not np.isfinite(z).all(): raise ValueError('Nonfinite input')
            self.prep[key]=(ff,im,sc,torch.as_tensor(z,device=DEVICE))
        y_es=y[splits['Val_ES']]; self.base=np.maximum(np.mean(np.abs(y_es),axis=0),1e-8)
    def windows(self,x,ids,lb): return x[self.anc[ids,None]-torch.arange(lb-1,-1,-1,device=DEVICE)[None,:]]
    @torch.inference_mode()
    def predict(self,model,cfg,split):
        model.eval(); x=self.prep[cfg['profile']][3]; ix=torch.as_tensor(self.splits[split],device=DEVICE); out=[]
        for i in ix.split(128): out.append(model(self.windows(x,i,cfg['lookback'])).float().cpu())
        return self.ys.inverse_transform(torch.cat(out).numpy())
    def score(self,p):
        y=self.meta.iloc[self.splits['Val_ES']][['Actual_Spot_Log_Return','Actual_F1M_Log_Return']].to_numpy(); return float((np.mean(np.abs(y-p),axis=0)/self.base)@np.array([.25,.75]))

def config_from_params(family,p):
    lb=int(p['lookback']); hidden=int(p.get('hidden_dim',32)); patch=int(p.get('patch',8)); heads=int(p.get('heads',4)); layers=int(p.get('layers',1)); dropout=float(p.get('dropout',.1))
    mc=dict(hidden_dim=hidden,layers=layers,dropout=dropout,lookback=lb,output_dim=2,heads=heads,patch=min(lb,patch),stride=max(1,min(lb,patch)//2))
    if family in ('ConvGRU','DLinear','CausalTCN'): mc['kernel']=int(p.get('kernel',5))
    return dict(model=family,profile=p['profile'],lookback=lb,model_config=mc,lr=float(p['lr']),weight_decay=float(p['weight_decay']),batch_size=int(p['batch_size']),spot_weight=float(p['spot_weight']),direction_weight=float(p['direction_weight']))

def train_one(prep,cfg,trial,seed,epochs,patience,out,h):
    seed_all(seed); ff,im,sc,x=prep.prep[cfg['profile']]; model=CLASSES[cfg['model']](len(ff),**cfg['model_config']).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']); amp=DEVICE.type=='cuda'
    try: gs=torch.amp.GradScaler('cuda',enabled=amp)
    except (AttributeError,TypeError): gs=torch.cuda.amp.GradScaler(enabled=amp)
    w=cfg['spot_weight']; dw=cfg['direction_weight']; shift=float(prep.ys.mean_[1]/prep.ys.scale_[1]); loss_fn=nn.HuberLoss(delta=1.,reduction='none')
    best=None; value=np.inf; stale=0; epbest=0; hist=[]
    try:
        for ep in range(1,epochs+1):
            model.train(); losses=[]
            for ix in prep.tr[torch.randperm(len(prep.tr),device=DEVICE)].split(cfg['batch_size']):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=amp):
                    yh=model(prep.windows(x,ix,cfg['lookback'])); y=prep.Y[ix]; l=loss_fn(yh,y).mean(0); loss=w*l[0]+(1-w)*l[1]
                    if dw: loss=loss+dw*NF.binary_cross_entropy_with_logits(2*(yh[:,1].float()+shift),(y[:,1]+shift>0).float())
                if not torch.isfinite(loss): raise FloatingPointError('Training loss nonfinite')
                gs.scale(loss).backward(); gs.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.); gs.step(opt); gs.update(); losses.append(loss.detach())
            val=prep.score(prep.predict(model,cfg,'Val_ES')); hist.append(dict(epoch=ep,objective=val,train_loss=float(torch.stack(losses).mean().cpu())))
            if not np.isfinite(val): raise FloatingPointError('Nonfinite objective')
            if val<value-1e-9: value=val; best=cpu_tree(model.state_dict()); epbest=ep; stale=0
            else: stale+=1
            trial.report(val,ep)
            if trial.should_prune(): raise optuna.TrialPruned()
            if ep>=3 and stale>=patience: break
        b=dict(version='V15_nested_ablation' ,horizon=h,horizon_minutes=HORIZONS[h]*5,model_family=cfg['model'],model_config=cfg['model_config'],feature_names=ff,n_features=len(ff),lookback=cfg['lookback'],config=cfg,state_dict=best,imputer=im,input_scaler=sc,target_scaler=prep.ys,best_epoch=epbest,objective=value,seed=seed)
        path=out/'bundles'/f'{cfg["model"]}_{trial.number:03d}.joblib'; atomic_joblib(b,path); trial.set_user_attr('bundle',str(path.name)); trial.set_user_attr('best_epoch',epbest)
        return value
    finally:
        write_csv(pd.DataFrame(hist),out/'epochs'/f'{cfg["model"]}_{trial.number:03d}.csv'); del model,opt; gc.collect()
        if DEVICE.type=='cuda': torch.cuda.empty_cache()

def environment():
    return {k:md.version(k) for k in ['numpy','pandas','scikit-learn','torch','joblib','optuna']}

def engine_digest(): return sha(Path(__file__))

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def exclusive_json(p,x):
    with Path(p).open('x',encoding='utf-8') as f: json.dump(jsonable(x),f,indent=2,ensure_ascii=False,allow_nan=False)

def normalized_hash(x): return hashlib.sha256(json.dumps(jsonable(x),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

# === New, predeclared protocol. No prior checkpoint or outcome enters the search. ===
DEV_END = pd.Timestamp('2026-12-06')
DEV_BEGIN = pd.Timestamp('2020-05-11')  # provisional; REGISTER and CHECK_REG restore measured shared first bar
KNOWN_PRICE_SHA256 = ['82dbc5a304107a47e6d2f5dcf8bc0a37b7e252c5be578c2d082c96a95ccb863f',
                      'e521660ceda7ecc6057510afd538dceb5d759b93d8c10b3162908ad54adf4933']
FAMILIES = ('BiLSTM','ConvGRU','PatchTST','iTransformer','TiDE','TSMixer','DLinear','CausalTCN')
LOOKBACK = 96
RF_TREES = 48
RF_FOLDS = 3
PROFILE_SIZE = {'compact':12,'standard':20,'expanded':28}
MAX_EPOCHS = 8
PATIENCE = 2
BOOT_REPS = 4000
BLOCK_DAYS = 5
ALPHA = .05
YCOL = ['Actual_Spot_Log_Return','Actual_F1M_Log_Return']
PCOL = ['Predicted_Spot_Log_Return','Predicted_F1M_Log_Return']
# Every outer block is evaluated once with an inner-selected model and policy.
# All of these dates have been exposed in the earlier research: DEVELOPMENT ONLY.
OUTER_BOUNDS = {
    'outer_1': ['2025-01-01','2025-02-01','2025-03-01','2025-04-01','2025-07-01','2026-01-01'],
    'outer_2': ['2025-07-01','2025-08-01','2025-09-01','2025-10-01','2026-01-01','2026-07-01'],
    'outer_3': ['2026-01-01','2026-02-01','2026-03-01','2026-04-01','2026-07-01','2026-12-06'],
}
FINAL_BOUNDS = ['2026-06-01','2026-07-01','2026-08-01','2026-09-01','2026-12-06']
# Fixed configurations (not adjusted by results). 24 neural trials/horizon/fold.
GRID = [dict(profile='compact',lookback=12,hidden_dim=32,layers=1,dropout=.10,lr=.001,weight_decay=1e-4,batch_size=256,spot_weight=.25,direction_weight=0.,heads=4,patch=4,kernel=3),
        dict(profile='standard',lookback=48,hidden_dim=64,layers=2,dropout=.20,lr=.0003,weight_decay=1e-4,batch_size=256,spot_weight=.25,direction_weight=.05,heads=4,patch=8,kernel=5),
        dict(profile='expanded',lookback=96,hidden_dim=96,layers=2,dropout=.25,lr=.00015,weight_decay=5e-4,batch_size=128,spot_weight=.25,direction_weight=0.,heads=4,patch=16,kernel=7)]
# Symmetric rules only; no search over side, schedules, routes, quantiles, or the Test.
POLICIES = [dict(name='cost_0',kind='cost',family='cost',kb=0.,ks=0.,bb=0.,bs=0.),
            dict(name='cost_0.5sigma',kind='cost',family='cost',kb=.5,ks=.5,bb=0.,bs=0.),
            dict(name='cost_1sigma',kind='cost',family='cost',kb=1.,ks=1.,bb=0.,bs=0.),
            dict(name='agreement_0.5sigma',kind='agreement',family='agreement',kb=.5,ks=.5,bb=0.,bs=0.)]
POLICY_ALPHA = ALPHA/(len(POLICIES)*len(HORIZONS)*2)
TEST_ALPHA = ALPHA/(3*len(HORIZONS)) # three endpoints x three horizons
MIN_COVERAGE = .95  # development only; final test requires exact complete scheduled coverage


def price_features(spot,fut):
    # Common price-only control; sentiment appended separately for matched ablation.
    f,spec=build_market_features(spot)
    f,spec=add_extended_features(spot,fut,f,spec)
    f,spec=add_classical_indicators(spot,f,spec)
    b=f['BASIS_PCT']; f['BASIS_Z_60']=safe_div(b-b.rolling(60).mean(),b.rolling(60).std(ddof=0))
    spec['BASIS_Z_60']=dict(feature='BASIS_Z_60',group='context',formula='(log(F/C)-mean60)/std60',reference='trailing basis',old_candidate=False)
    return f.replace([np.inf,-np.inf],np.nan),spec


def bounds_for(dates):
    # 1 calendar day gap after each boundary; all labels must end strictly before the next boundary.
    d=list(map(pd.Timestamp,dates)); keys=['Train','Val_ES','Rank','Cal','Tune']+(['Outer'] if len(d)==6 else [])
    starts=[DEV_BEGIN]+[x+pd.Timedelta(days=1) for x in d[:-1]]
    return dict(zip(keys,zip(starts,d)))


def index_split(meta,bounds):
    z={k:np.flatnonzero((meta.Decision_Time>=a)&(meta.Target_Date<b)) for k,(a,b) in bounds.items()}
    for k,ix in z.items():
        if len(ix)<50: raise RuntimeError(f'{k}: insufficient complete labels ({len(ix)})')
    for a,b in zip(z,list(z)[1:]):
        assert meta.Target_Date.iloc[z[a]].max()<meta.Decision_Time.iloc[z[b]].min()
    return z


def rf_profiles(h,meta,train_idx,f,spec,out):
    # Each outer fold and final fit independently learns its own feature ranking on Train only.
    m=meta.iloc[train_idx].reset_index(drop=True); x=f.iloc[m.Anchor_Index.to_numpy(int)].reset_index(drop=True)
    y=m[YCOL].to_numpy(float)*1e4
    coverage=x.notna().mean(); cols=[c for c in x if coverage[c]>=.25 and x[c].nunique()>1]
    if len(cols)<8: raise RuntimeError('Insufficient varying price features')
    xx=x[cols].to_numpy(float); days=pd.DatetimeIndex(m.Decision_Time.dt.normalize().unique()).sort_values(); chunks=np.array_split(days,RF_FOLDS+1)
    rows=[]; rng=np.random.default_rng(SEED+HORIZONS[h]); w=np.array([.25,.75])
    for i in range(1,RF_FOLDS+1):
        lo=pd.Timestamp(chunks[i][0]); hi=pd.Timestamp(chunks[i][-1])+pd.Timedelta(days=1)
        tr=np.flatnonzero(m.Target_Date<lo); va=np.flatnonzero((m.Decision_Time>=lo)&(m.Target_Date<hi))
        if len(tr)<30 or len(va)<30: raise RuntimeError('Insufficient RF fold')
        assert m.Target_Date.iloc[tr].max()<m.Decision_Time.iloc[va].min()
        if len(tr)>16000: tr=tr[np.linspace(0,len(tr)-1,16000,dtype=int)]
        if len(va)>1200:
            blocks=[va[j:j+12] for j in range(0,len(va),12)]
            va=np.concatenate([blocks[j] for j in np.linspace(0,len(blocks)-1,100,dtype=int)])
        im=SimpleImputer(strategy='median',keep_empty_features=True).fit(xx[tr]); xt=im.transform(xx[tr]); xv=im.transform(xx[va]); sd=np.maximum(y[tr].std(0),1e-6)
        rf=RandomForestRegressor(n_estimators=RF_TREES,max_depth=9,min_samples_leaf=16,max_features=.75,n_jobs=min(4,os.cpu_count() or 1),random_state=SEED+i)
        rf.fit(xt,y[tr]/sd)
        def loss(a): return float(np.mean(np.abs(y[va]-rf.predict(a)*sd),axis=0)@w)
        baseline=loss(xv); blocks=[np.arange(j,min(j+12,len(va))) for j in range(0,len(va),12)]
        perms=[np.concatenate([blocks[j] for j in rng.permutation(len(blocks))]) for _ in range(2)]
        for j,c in enumerate(cols):
            gains=[]
            for perm in perms:
                zz=xv.copy(); zz[:,j]=xv[perm,j]; gains.append(loss(zz)-baseline)
            rows.append(dict(fold=i,feature=c,delta_mae_bps=float(np.mean(gains)),base_mae_bps=baseline))
    long=pd.DataFrame(rows); rank=long.groupby('feature').delta_mae_bps.agg(median_gain='median',mean_gain='mean',positive_folds=lambda a:int((a>0).sum())).reset_index()
    rank['stable']=(rank.median_gain>0)&(rank.positive_folds>=2); rank['coverage']=rank.feature.map(coverage)
    rank=rank.sort_values(['stable','median_gain','feature'],ascending=[False,False,True]).reset_index(drop=True)
    corr=x[cols].corr(method='spearman',min_periods=20).abs(); chosen=[]
    # Stable positive only if available; deterministic train-only fallback ensures at least 4 inputs.
    for c in rank.loc[rank.stable,'feature']:
        if not any(pd.notna(corr.loc[c,q]) and corr.loc[c,q]>=.92 for q in chosen): chosen.append(c)
    if len(chosen)<4:
        for c in rank.feature:
            if c not in chosen: chosen.append(c)
            if len(chosen)>=4: break
    profiles={k:chosen[:n] for k,n in PROFILE_SIZE.items()}; info=[]
    for k,ff in profiles.items():
        for j,c in enumerate(ff):
            r=rank.set_index('feature').loc[c]; info.append(dict(profile=k,order=j+1,**spec[c],rf_stable=bool(r.stable),rf_median_gain=float(r.median_gain),positive_folds=int(r.positive_folds),selection_reason='stable RF + redundancy filter' if r.stable else 'predeclared minimum-input fallback'))
    write_csv(long,out/'rf_fold_importance.csv'); write_csv(rank,out/'rf_stability_rank.csv'); write_csv(pd.DataFrame(info),out/'feature_profiles.csv')
    return profiles


def predict_raw(bundle,features,anchors):
    anchors=np.asarray(anchors,dtype=int)
    if bundle.get('model_family')=='Zero': return np.zeros((len(anchors),2),float)
    ff=bundle['feature_names']; lb=bundle['lookback']
    if len(anchors)==0 or np.min(anchors)<lb-1: raise RuntimeError('Insufficient causal history')
    raw=features[ff].to_numpy(float); x=bundle['input_scaler'].transform(bundle['imputer'].transform(raw)).astype('float32')
    if not np.isfinite(x).all(): raise RuntimeError('Nonfinite inference input')
    z=torch.as_tensor(x,device=DEVICE); anc=torch.as_tensor(anchors,device=DEVICE); off=torch.arange(lb-1,-1,-1,device=DEVICE)
    model=CLASSES[bundle['model_family']](len(ff),**bundle['model_config']).to(DEVICE); model.load_state_dict(bundle['state_dict']); model.eval(); preds=[]
    with torch.inference_mode():
        for ix in anc.split(128): preds.append(model(z[ix[:,None]-off[None,:]]).float().cpu())
    pp=bundle['target_scaler'].inverse_transform(torch.cat(preds).numpy()); del model,z
    if not np.isfinite(pp).all(): raise RuntimeError('Nonfinite predictions')
    return pp


def forecast_score(meta,pred):
    # Fixed primary objective independent of PnL; zero baseline score is 1.
    y=meta[YCOL].to_numpy(float); base=np.maximum(np.mean(np.abs(y),axis=0),1e-8)
    return float((np.mean(np.abs(y-pred),axis=0)/base)@np.array([.25,.75]))


def schedule_mask(dec,h):
    # Use only the clock. First slot requires the first completed 5m bar.
    mins=dec.dt.hour*60+dec.dt.minute; mask=np.zeros(len(dec),bool); horizon=5*HORIZONS[h]
    for st,en in SESSIONS:
        a=int(st[:2])*60+int(st[3:])+5; b=int(en[:2])*60+int(en[3:]); mask|=((mins>=a)&(mins+horizon<=b)&((mins-a)%horizon==0)).to_numpy()
    return mask


def slots_for_days(days,h,all_decisions=False):
    horizon=5*HORIZONS[h]; offsets=[]
    for st,en in SESSIONS:
        a=int(st[:2])*60+int(st[3:])+5; b=int(en[:2])*60+int(en[3:]); offsets.extend(range(a,b-horizon+1,5 if all_decisions else horizon))
    return pd.DatetimeIndex([pd.Timestamp(d)+pd.Timedelta(minutes=m) for d in days for m in offsets])


def daily_pnl(ledger,days):
    return ledger.groupby(ledger.Decision_Time.dt.normalize()).NetPnL.sum().reindex(pd.DatetimeIndex(days),fill_value=0.).to_numpy(float)


def block_interval(pnl,alpha,seed=SEED):
    # Circular moving-block bootstrap, one-sided lower bound + two-sided descriptive 95% CI.
    # Approximate under weak dependence/stability; not a proof of edge.
    a=np.asarray(pnl,float); n=len(a)
    if n<20: return dict(lcb_vnd_per_day=None,ci95_low=None,ci95_high=None,n_days=n)
    rng=np.random.default_rng(seed); starts=rng.integers(0,n,(BOOT_REPS,int(np.ceil(n/BLOCK_DAYS))))
    ix=(starts[...,None]+np.arange(BLOCK_DAYS))%n; means=a[ix.reshape(BOOT_REPS,-1)[:,:n]].mean(1)
    return dict(lcb_vnd_per_day=float(np.quantile(means,alpha)),ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)),n_days=n,alpha=alpha)


def fixed_backtest(p,pol,resid,slip_ticks=1):
    # Caller has constructed the frozen nonoverlapping fixed clock universe.
    return backtest(TradeData(p,'adaptive'),pol,resid,slip_ticks=slip_ticks,detail=True)


def predict_on_labels(bundle,f,meta): return make_forecast_df(meta,predict_raw(bundle,f,meta.Anchor_Index))


def save_forecasts(p,out,prefix,h):
    write_csv(p,out/f'{prefix}_predictions.csv')
    metrics=forecast_metrics(p); baseline=forecast_metrics(make_forecast_df(p,np.zeros((len(p),2))))
    for k in metrics:
        metrics[k]['zero_mae_return_bps']=baseline[k]['mae_return_bps']; metrics[k]['relative_mae']=metrics[k]['mae_return_bps']/max(baseline[k]['mae_return_bps'],1e-12)
        # Futures price metric using actual next open is conditional; reference-close proxy is live-available.
    live=p.F1M_Ref_Close.to_numpy()*np.exp(p.Predicted_F1M_Log_Return.to_numpy()); truth=p.F1M_Exit_Close.to_numpy()
    metrics['futures']['rmse_close_proxy_at_decision']=float(np.sqrt(np.mean((truth-live)**2))); metrics['futures']['mape_close_proxy_at_decision_pct']=float(np.mean(np.abs((truth-live)/truth))*100)
    rows=[dict(horizon=h,market=k,**v) for k,v in metrics.items()]; write_csv(pd.DataFrame(rows),out/f'{prefix}_forecast_metrics.csv'); return rows


def historical_slots(meta,days,h,all_decisions=False):
    expected=slots_for_days(days,h,all_decisions); p=meta.loc[meta.Decision_Time.isin(expected)].sort_values('Decision_Time').reset_index(drop=True)
    if p.Decision_Time.duplicated().any(): raise RuntimeError('Duplicate decision timestamps')
    coverage=len(p)/max(1,len(expected)); missing=expected.difference(pd.DatetimeIndex(p.Decision_Time)); return p,coverage,missing

# ===== V15: paired feature ablation, WFE and frozen paper-inference =====
ARMS=('price_only','price_sentiment')
NEWS_HASH='400e4c4fb2fb2d20458080561de547a226b6be2ff5c85b562e1d3ea6df335a10'
NEWS_DELAY_MIN=30
FINTA_MODEL='Marky12345/BigData_2026'
FINTA_RECIPE='title-clean-v1-pyvi-posttokens-max256'
SENT_COUNT={'compact':1,'standard':2,'expanded':3}
POLICY_ALPHA=ALPHA/(len(POLICIES)*len(HORIZONS)*len(ARMS))
TEST_ALPHA=ALPHA/(3*len(HORIZONS)) # selected trading, selected forecast vs zero, paired sentiment forecast
SENT_NAMES=('SENT_DIR_1H','SENT_DIR_2H','SENT_DIR_4H','SENT_DIR_PREV4H','SENT_SURPRISE_4H','SENT_INTENSITY_4H','SENT_COUNT_4H','SENT_COUNT_SURPRISE')
DIR_NAMES=set(SENT_NAMES[:5])


def canonical_article(v):
    if pd.isna(v) or not str(v).strip(): return ''
    s=str(v).strip(); s=s if '://' in s else 'https://'+s.lstrip('/')
    try:
        u=urlsplit(s); host=(u.hostname or '').lower(); path=u.path.rstrip('/')
        if not host or not path: return ''
        if host in ('cafef.vn','www.cafef.vn','m.cafef.vn'):
            m=re.search(r'-(\d{15,19})\.chn$',path,re.I)
            return 'cafef:'+m.group(1) if m else 'cafef:'+path
        return host+path
    except ValueError: return ''


def news_raw(path):
    # Read only the explicitly designated article-level CSV, not precomputed 5m features.
    keep={'master_article_key','article_id','url','published_at','finta_sentiment_score','finta_revision','finta_precision','available_at_model_compatible','available_at_live_safe','scraped_at','finta_scored_at','field'}
    a=pd.read_csv(path,usecols=lambda c:c in keep,low_memory=False,encoding='utf-8-sig')
    need={'published_at','finta_sentiment_score','finta_revision'}
    if not need<=set(a): raise ValueError(f'Missing article columns: {need-set(a)}')
    a['published_at']=parse_series(a.published_at)
    if a.published_at.isna().any(): raise ValueError('Invalid publication timestamps; repair source with reviewer before REGISTER')
    a['finta_sentiment_score']=pd.to_numeric(a.finta_sentiment_score,errors='coerce')
    a['finta_revision']=a.finta_revision.fillna('').astype(str).str.strip()
    a['finta_precision']=a.get('finta_precision',pd.Series('',index=a.index)).fillna('').astype(str).str.strip().str.lower()
    return a


def resolve_news_config(path,mode,revision='',precision=''):
    if mode not in ('replay','pit'): raise ValueError('NEWS_DEV_MODE must be replay or pit')
    a=news_raw(path)
    if (a.published_at>=DEV_END).any(): raise ValueError('Development news must be physically separated from future publications')
    valid=a.finta_sentiment_score.between(-1,1)&a.finta_revision.str.fullmatch(r'[0-9a-fA-F]{40,64}')
    if not valid.any(): raise ValueError('No documented immutable FiNTA revision; provide properly versioned article scores')
    counts=a.loc[valid,'finta_revision'].value_counts()
    rev=revision.strip() or sorted(counts.index,key=lambda r:(-int(counts[r]),r))[0]
    if rev not in counts: raise ValueError('Requested revision not present in historical news')
    p=a.loc[valid & a.finta_revision.eq(rev),'finta_precision']; p=p[p.isin(['fp32','fp16'])]
    pc=p.value_counts(); pr=precision.strip().lower() or (sorted(pc.index,key=lambda r:(-int(pc[r]),r))[0] if len(pc) else 'fp32')
    if pr not in ('fp32','fp16'): raise ValueError('Invalid FiNTA precision')
    if mode=='pit' and not len(pc): raise ValueError('PIT needs documented scoring precision')
    return dict(dev_mode=mode,model=FINTA_MODEL,revision=rev,precision=pr,recipe=FINTA_RECIPE,delay_minutes=NEWS_DELAY_MIN,revision_rule='explicit or largest documented article count before training; lexical tie break',revision_counts={str(k):int(v) for k,v in counts.items()},precision_counts={str(k):int(v) for k,v in pc.items()})


def load_news(path,cfg,mode,start=None,end=None):
    # replay = publication+fixed delay simulation, never assert historical PIT.
    # pit/forward/live = actual ingest+score timestamps and fixed scorer revision.
    a=news_raw(path); total=len(a)
    if end is not None and (a.published_at>=end).any(): raise ValueError('News source contains publications beyond interval')
    if start is not None and (a.published_at<start).any(): raise ValueError('News source contains pre-interval publications; use separate archive')
    if mode not in ('replay','pit','forward','live'): raise ValueError(mode)
    precision=a.finta_precision.eq(cfg['precision'])
    if mode=='replay': precision |= a.finta_precision.eq('') # explicitly disclosed missing metadata
    field=a.get('field',pd.Series('',index=a.index)).fillna('').astype(str).str.lower().str.strip()
    eligible=a.finta_revision.eq(cfg['revision']) & precision & a.finta_sentiment_score.between(-1,1) & ~field.isin(['other','irrelevant','unrelated'])
    if mode in ('forward','live') and (~eligible & ~field.isin(['other','irrelevant','unrelated'])).any(): raise ValueError('Forward/live news contains incompatible revision, precision or score. No silently changing scorer.')
    a=a.loc[eligible].copy()
    def ts(col): return parse_series(a[col]) if col in a else pd.Series(pd.NaT,index=a.index,dtype='datetime64[ns]')
    pub=a.published_at; crawl=ts('scraped_at'); score=ts('finta_scored_at'); proxy=ts('available_at_model_compatible'); live=ts('available_at_live_safe')
    minimum=pub+pd.Timedelta(minutes=cfg['delay_minutes'])
    proven=crawl.notna() & score.notna() & (crawl>=pub) & (score>=crawl)
    if mode=='replay': avail=pd.concat([minimum,proxy],axis=1).max(axis=1)
    else:
        if mode in ('forward','live') and not proven.all(): raise ValueError('Forward/live requires actual crawl and scoring timestamp for every eligible article')
        avail=pd.concat([minimum,proxy,crawl,score,live],axis=1).max(axis=1).where(proven)
    a['available']=avail
    # For replay a retrospectively scored record is never described as a historically observed score.
    # Articles available after the development boundary are not usable in development.
    a=a.loc[a.available.notna()].copy()
    if end is not None: a=a.loc[a.available<end].copy()
    url=a.get('url',pd.Series('',index=a.index)).map(canonical_article)
    master=a.get('master_article_key',pd.Series('',index=a.index)).fillna('').astype(str).str.strip()
    aid=a.get('article_id',pd.Series('',index=a.index)).fillna('').astype(str).str.strip()
    a['identity']=url.where(url.ne(''),master.where(master.ne(''),aid))
    if a.identity.eq('').any(): raise ValueError('Need stable article identity; do not deduplicate by future knowledge')
    # Conflicting scores with exactly the same first availability have no causal tie breaker.
    same=a.groupby(['identity','available']).finta_sentiment_score.nunique()
    if (same>1).any(): raise ValueError('Conflicting same-time article scores; independent source audit required')
    a=a.sort_values(['available','identity'],kind='stable').drop_duplicates('identity',keep='first').reset_index(drop=True)
    audit=dict(mode=mode,rows_raw=total,rows_usable=len(a),rows_with_actual_timestamps=int(proven.sum()),revision=cfg['revision'],precision=cfg['precision'],missing_precision_usable=int(a.finta_precision.eq('').sum()),earliest_available=str(a.available.min()),latest_available=str(a.available.max()),publication_proxy_only=(mode=='replay'))
    return a,audit


def sentiment_frame(news,decisions):
    # Every window is [t-window, t), STRICTLY excludes score arriving exactly at decision.
    # News delay based on fixed 30m, and actual scoring timestamps in PIT/live.
    a=news.sort_values('available',kind='stable'); ts=a.available.to_numpy(dtype='datetime64[ns]').astype(np.int64); score=a.finta_sentiment_score.to_numpy(float)
    dt=pd.DatetimeIndex(decisions); times=dt.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    def wmean(window,lag,tau,absolute=False):
        right=times-lag*NS_MIN; left=right-window*NS_MIN
        lo=np.searchsorted(ts,left,side='left'); hi=np.searchsorted(ts,right,side='left'); z=np.full(len(times),np.nan)
        for j in np.flatnonzero(hi>lo):
            s=score[lo[j]:hi[j]]; w=np.exp(-(right[j]-ts[lo[j]:hi[j]])/NS_MIN/tau); z[j]=np.average(np.abs(s) if absolute else s,weights=w)
        return z,hi-lo
    a1,_=wmean(60,0,30); a2,_=wmean(120,0,60); a4,n=wmean(240,0,120); p4,np4=wmean(240,240,120); intensity,_=wmean(240,0,120,True)
    return pd.DataFrame(dict(SENT_DIR_1H=a1,SENT_DIR_2H=a2,SENT_DIR_4H=a4,SENT_DIR_PREV4H=p4,SENT_SURPRISE_4H=a4-p4,SENT_INTENSITY_4H=intensity,SENT_COUNT_4H=np.log1p(n),SENT_COUNT_SURPRISE=np.log1p(n)-np.log1p(np4)))


def features_both(spot,fut,news):
    f,spec=price_features(spot,fut); sf=sentiment_frame(news,spot.Decision_Time)
    formulas=['EW mean FiNTA, 1h tau30','EW mean FiNTA, 2h tau60','EW mean FiNTA, 4h tau120','EW mean FiNTA in [t-8h,t-4h), tau120','current 4h minus previous 4h','EW mean abs(FiNTA),4h tau120','log1p(article count in 4h)','log1p(current count) - log1p(previous count)']
    for c,formula in zip(SENT_NAMES,formulas):
        f[c]=sf[c].to_numpy(); spec[c]=dict(feature=c,group='sentiment',formula=formula+'; availability < decision',reference='FiNTA signed score; preregistered causal aggregation',old_candidate=False)
    return f,spec


def paired_profiles(h,meta,split,f,spec,price_out,sent_out):
    # Identical price inputs; append predeclared number of sentiment features.
    # RF learns on Train only; never optimize a feature group using outer/Test.
    fp=f.drop(columns=list(SENT_NAMES)); ps={c:spec[c] for c in fp}
    p=rf_profiles(h,meta,split['Train'],fp,ps,price_out)
    rf_profiles(h,meta,split['Train'],f,spec,sent_out)
    rank=pd.read_csv(sent_out/'rf_stability_rank.csv'); ranked=rank.loc[rank.feature.isin(SENT_NAMES)].copy()
    signed=ranked.loc[ranked.feature.isin(DIR_NAMES)]
    if signed.empty: raise RuntimeError(f'{h}: no sufficiently covered varying sentiment direction in Train; cannot run paired ablation. Check news provenance/coverage before new registration.')
    first=signed.iloc[0].feature; order=[first]+[c for c in ranked.feature if c!=first]
    # Same price profile + at least one actual score-derived feature. Negative importance is disclosed, not claimed useful.
    combos={k:list(v)+order[:SENT_COUNT[k]] for k,v in p.items()}; info=[]; r=rank.set_index('feature'); rp=pd.read_csv(price_out/'rf_stability_rank.csv').set_index('feature')
    for k,ff in combos.items():
        for j,c in enumerate(ff):
            q=(r if c in SENT_NAMES else rp).loc[c]
            why=('paired price control; Train RF' if c not in SENT_NAMES else ('Train RF stable sentiment' if bool(q.stable) else 'preregistered ablation input, not proven helpful by RF'))
            info.append(dict(profile=k,order=j+1,**spec[c],rf_stable=bool(q.stable),rf_median_gain=float(q.median_gain),positive_folds=int(q.positive_folds),selection_reason=why))
    write_csv(pd.DataFrame(info),sent_out/'feature_profiles.csv')
    return p,combos


def choose_arm(locks):
    # The only selection metric is Rank forecast error, not Tune, Outer, WFE or Test PnL.
    return min(ARMS,key=lambda a:(locks[a]['rank_score'],ARMS.index(a)))


def wfe_row(h,fold,arm,is_pnl,is_days,oos_pnl,oos_days,is_trades,oos_trades):
    a=float(is_pnl)/max(1,is_days); b=float(oos_pnl)/max(1,oos_days)
    valid=is_days>0 and oos_days>0 and a>0 and is_trades>0
    return dict(horizon=h,fold=fold,arm=arm,is_net_pnl_vnd=is_pnl,is_days=is_days,is_trades=is_trades,oos_net_pnl_vnd=oos_pnl,oos_days=oos_days,oos_trades=oos_trades,is_annualized_arithmetic_pct=252*a/CAPITAL*100,oos_annualized_arithmetic_pct=252*b/CAPITAL*100,wfe_pct=100*b/a if valid else np.nan,wfe_defined=bool(valid),note='OOS/IS daily net profit; 50% heuristic only' if valid else 'undefined: nonpositive IS or no IS trades')


def paired_result(h,fold,frames,days,strict=False):
    a,b=(frames[k].sort_values('Decision_Time').reset_index(drop=True) for k in ARMS)
    if not a.Decision_Time.equals(b.Decision_Time) or not a.Target_Date.equals(b.Target_Date): raise RuntimeError('Paired sample universes differ')
    np.testing.assert_allclose(a[YCOL].to_numpy(),b[YCOL].to_numpy())
    actual=a.Actual_F1M_Log_Return.to_numpy(); la=np.abs(actual-a.Predicted_F1M_Log_Return.to_numpy())*1e4; lb=np.abs(actual-b.Predicted_F1M_Log_Return.to_numpy())*1e4
    z=pd.DataFrame({'date':a.Decision_Time.dt.normalize(),'improvement_bps':la-lb}); daily=z.groupby('date').improvement_bps.mean().reindex(days)
    missing_days=int(daily.isna().sum())
    if strict and missing_days: raise RuntimeError('Paired forecast days incomplete')
    daily=daily.dropna()
    ci=block_interval(daily.to_numpy(),TEST_ALPHA)
    return dict(horizon=h,fold=fold,n=len(a),paired_days=len(daily),missing_days=missing_days,price_mae_bps=float(la.mean()),sentiment_mae_bps=float(lb.mean()),delta_mae_bps=float(la.mean()-lb.mean()),mae_improvement_pct=float(100*(la.mean()-lb.mean())/max(la.mean(),1e-12)),daily_mean_improvement_bps=float(daily.mean()),adjusted_lcb_bps=ci['lcb_vnd_per_day'],ci95_low_bps=ci['ci95_low'],ci95_high_bps=ci['ci95_high'],positive_adjusted_lcb=bool(ci['lcb_vnd_per_day'] is not None and ci['lcb_vnd_per_day']>0)),daily


def paired_backtest_row(row,metrics):
    # Difference between independently tuned policies, descriptive, not causal PnL attribution.
    a,b=(metrics[k] for k in ARMS)
    row.update(price_net_pnl_vnd=a['net_pnl_vnd'],sentiment_net_pnl_vnd=b['net_pnl_vnd'],delta_net_pnl_vnd=b['net_pnl_vnd']-a['net_pnl_vnd'],price_sharpe=a['daily_sharpe'],sentiment_sharpe=b['daily_sharpe'])
    return row


def pooled_wfe(rows):
    out=[]; df=pd.DataFrame(rows)
    for (h,arm),g in df.groupby(['horizon','arm'],sort=False):
        z=wfe_row(h,'pooled',arm,g.is_net_pnl_vnd.sum(),g.is_days.sum(),g.oos_net_pnl_vnd.sum(),g.oos_days.sum(),g.is_trades.sum(),g.oos_trades.sum()); z['folds']=len(g); z['defined_folds']=int(g.wfe_defined.sum()); z['positive_oos_folds']=int((g.oos_net_pnl_vnd>0).sum()); z['oos_positive_profit_concentration_pct']=float(100*g.oos_net_pnl_vnd.clip(lower=0).max()/g.oos_net_pnl_vnd.clip(lower=0).sum()) if g.oos_net_pnl_vnd.clip(lower=0).sum()>0 else np.nan; out.append(z)
    return out

def fit_select(h,meta,f,spec,splits,out,tune_days,grid=GRID,families=FAMILIES,epochs=MAX_EPOCHS,profiles=None):
    out.mkdir(parents=True,exist_ok=True)
    for name in ('bundles','epochs','trials'): (out/name).mkdir(exist_ok=True)
    lock_path=out/'locked_selection.json'
    if lock_path.exists():
        lock=read_json(lock_path)
        if sha(out/'winner_bundle.joblib')!=lock['bundle_sha256']: raise RuntimeError('Locked checkpoint changed')
        for name,v in lock['audit_sha256'].items():
            if sha(out/name)!=v: raise RuntimeError('Inner audit changed')
        return lock
    if profiles is None: profiles=rf_profiles(h,meta,splits['Train'],f,spec,out)
    prep=Prepared(meta,splits,f,profiles); rank_meta=meta.iloc[splits['Rank']].reset_index(drop=True)
    records=[dict(id='Zero',family='Zero',rank_score=forecast_score(rank_meta,np.zeros((len(rank_meta),2))),es_score=1.,best_epoch=0,state='COMPLETE',params={})]
    # Restart of an interrupted candidate is an identical deterministic configuration, not a new search.
    for family in families:
        for j,params in enumerate(grid):
            tid=f'{family}_{j:02d}'; result_path=out/'trials'/f'{tid}.json'
            cfg=config_from_params(family,params)
            if result_path.exists():
                rec=read_json(result_path)
                if rec['params']!=params: raise RuntimeError('Trial configuration changed')
                if rec['state']=='COMPLETE':
                    if sha(out/'bundles'/rec['bundle'])!=rec['bundle_sha256']: raise RuntimeError('Candidate checkpoint changed')
                    if joblib.load(out/'bundles'/rec['bundle'])['feature_names']!=profiles[params['profile']]: raise RuntimeError('Resume feature profile changed')
            else:
                trial=optuna.trial.FixedTrial(params,number=j); seed=SEED+HORIZONS[h]*100+j
                print(f'{out.name} {h} {tid}: train/ES only',flush=True)
                try:
                    val=train_one(prep,cfg,trial,seed,epochs,PATIENCE,out,h)
                    name=trial.user_attrs['bundle']; b=joblib.load(out/'bundles'/name); pr=predict_raw(b,f,rank_meta.Anchor_Index)
                    rec=dict(id=tid,family=family,params=params,state='COMPLETE',es_score=float(val),rank_score=forecast_score(rank_meta,pr),best_epoch=b['best_epoch'],bundle=name,bundle_sha256=sha(out/'bundles'/name))
                    if not np.isfinite(rec['rank_score']): raise FloatingPointError('Nonfinite rank score')
                except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
                    rec=dict(id=tid,family=family,params=params,state='FAIL',error=type(exc).__name__,rank_score=None)
                    gc.collect()
                    if DEVICE.type=='cuda': torch.cuda.empty_cache()
                exclusive_json(result_path,rec)
            records.append(rec)
    del prep; gc.collect()
    # Report all candidate scores including failures; tie goes to zero, then deterministic trial id.
    write_csv(pd.DataFrame([{**r,'params':json.dumps(r['params'],sort_keys=True)} for r in records]),out/'all_model_trials.csv')
    good=[r for r in records if r['state']=='COMPLETE']
    winner=min(good,key=lambda r:(r['rank_score'],0 if r['id']=='Zero' else 1,r['id']))
    if winner['id']=='Zero': b=dict(model_family='Zero',horizon=h,horizon_minutes=HORIZONS[h]*5,feature_names=[],lookback=0,best_epoch=0)
    else: b=joblib.load(out/'bundles'/winner['bundle'])
    atomic_joblib(b,out/'winner_bundle.joblib')
    # Model identity fixed before Cal or Tune predictions. Persist independently of PnL.
    save_json(dict(winner=winner,bundle_sha256=sha(out/'winner_bundle.joblib')),out/'forecast_winner_before_policy.json')
    pcal=predict_on_labels(b,f,meta.iloc[splits['Cal']]); resid=float(np.std((pcal.Actual_F1M_Log_Return-pcal.Predicted_F1M_Log_Return)*1e4,ddof=1))
    pt,coverage,missing=historical_slots(meta.iloc[splits['Tune']],tune_days,h)
    if len(pt)==0: raise RuntimeError('No scheduled Tune labels')
    pt=predict_on_labels(b,f,pt); write_csv(pd.DataFrame({'missing_decision':missing}),out/'tune_missing_slots.csv')
    rows=[]; eligible=[]
    for pol in POLICIES+[FLAT_POLICY]:
        m,z=fixed_backtest(pt,pol,resid); m2,_=fixed_backtest(pt,pol,resid,2)
        dp=daily_pnl(z,tune_days); half=np.array_split(dp,2); ci=block_interval(dp,POLICY_ALPHA)
        passes=bool(pol['kind']!='flat' and winner['id']!='Zero' and coverage>=MIN_COVERAGE and m['trades']>=MIN_TRADES[h][0] and m['daily_sharpe']>0 and m['max_dd_pct']>=-MAX_DD_PCT and m2['net_pnl_vnd']>0 and all(x.sum()>0 for x in half) and ci['lcb_vnd_per_day'] is not None and ci['lcb_vnd_per_day']>0)
        row=dict(policy=pol['name'],passed=passes,coverage=coverage,stress_2tick_pnl=m2['net_pnl_vnd'],first_half_pnl=float(half[0].sum()),second_half_pnl=float(half[1].sum()),**ci,**m); rows.append(row)
        if passes: eligible.append((ci['lcb_vnd_per_day'],pol['name'],pol))
    write_csv(pd.DataFrame(rows),out/'all_policy_trials.csv')
    policy=max(eligible,key=lambda a:(a[0],a[1]))[2] if eligible else FLAT_POLICY
    mm,zz=fixed_backtest(pt,policy,resid); write_csv(zz,out/'tune_selected_trades.csv')
    names=['rf_fold_importance.csv','rf_stability_rank.csv','feature_profiles.csv','all_model_trials.csv','forecast_winner_before_policy.json','all_policy_trials.csv','tune_missing_slots.csv','tune_selected_trades.csv']
    lock=dict(horizon=h,model=winner['family'],trial=winner['id'],rank_score=winner['rank_score'],status='TRADE_ENABLED' if eligible else 'HOLD_ONLY',policy=policy,resid_bps=resid,feature_names=b['feature_names'],lookback=b['lookback'],best_epoch=b['best_epoch'],bundle_sha256=sha(out/'winner_bundle.joblib'),tune_coverage=coverage,tune_expected_days=len(tune_days),tune=mm,model_config=b.get('model_config',{}),audit_sha256={n:sha(out/n) for n in names})
    exclusive_json(lock_path,lock); return lock


def evaluate_locked(h,b,lock,f,meta,days,out,prefix,strict=False):
    p,cov,missing=historical_slots(meta,days,h,all_decisions=True)
    if strict and len(missing): raise RuntimeError('Final scheduled universe incomplete; no partial Test score allowed')
    if len(p)==0: raise RuntimeError('No complete scheduled labels')
    p=predict_on_labels(b,f,p); forecast=save_forecasts(p,out,prefix,h)
    trade_p=p.loc[schedule_mask(p.Decision_Time,h)].copy(); mm,zz=fixed_backtest(trade_p,lock['policy'],lock['resid_bps']); stress,_=fixed_backtest(trade_p,lock['policy'],lock['resid_bps'],2)
    write_csv(zz,out/f'{prefix}_trades.csv'); write_csv(pd.DataFrame({'missing_decision':missing}),out/f'{prefix}_missing_slots.csv')
    dp=daily_pnl(zz,days); write_csv(pd.DataFrame({'date':days,'net_pnl_vnd':dp}),out/f'{prefix}_daily_pnl.csv')
    ci=block_interval(dp,TEST_ALPHA); return dict(horizon=h,model=lock['model'],trial=lock['trial'],policy=lock['policy']['name'],coverage=cov,missing_slots=len(missing),stress_2tick_pnl=stress['net_pnl_vnd'],**ci,**mm),forecast



# ===== V15: registration, paired nested development, and immutable deployment =====
def registry_payload(dev_paths,news_path,news_mode,revision,precision,bar_convention,confirm_dev_unadjusted,start,expected_news_sha=NEWS_HASH,prep_receipt=None):
    if len(dev_paths)!=2 or len(set(map(str,dev_paths)))!=2: raise ValueError('Two explicit historical price CSVs required')
    ih=hashes(dev_paths)
    if list(ih.values())!=KNOWN_PRICE_SHA256: raise RuntimeError('Price snapshot differs from registered original. Never silently use updated files.')
    npth=Path(news_path).resolve()
    if not re.fullmatch(r'[0-9a-f]{64}',expected_news_sha) or not npth.is_file() or sha(npth)!=expected_news_sha: raise RuntimeError('News master differs from registered historical snapshot. No future news allowed.')
    if bar_convention not in ('bar_start','bar_close'): raise ValueError('Verify timestamp convention')
    global DEV_BEGIN
    if prep_receipt is None: raise RuntimeError('Run PREPARE first; audited full-master receipt required')
    prep_path=Path(prep_receipt).resolve(); prep=read_json(prep_path)
    prep=prepared_receipt(prep['source_path'],npth,dev_paths,bar_convention,prep_path)
    if news_mode!='replay' or expected_news_sha!=prep['output_sha256'] or revision!=prep['revision'] or precision!=prep['precision']: raise RuntimeError('Prepared sentiment configuration differs')
    pr=shared_price_range(dev_paths,bar_convention); DEV_BEGIN=pd.Timestamp(pr['first_common_bar'])
    if pr!=prep['price_range']: raise RuntimeError('Shared OHLCV date range changed since preparation')
    news_cfg=resolve_news_config(npth,news_mode,revision,precision)
    a,audit=load_news(npth,news_cfg,news_mode,end=DEV_END)
    print('News provenance audit:',audit)
    if audit['rows_usable']==0: raise RuntimeError('No usable sentiment observations. Do not fabricate news availability.')
    counts={k:int(((a.available>=DEV_BEGIN)&(a.available<pd.Timestamp(v[0]))).sum()) for k,v in list(OUTER_BOUNDS.items())+[('final',FINAL_BOUNDS)]}; print('Train-prefix article counts (metadata only):',counts)
    if min(counts.values())<30: raise RuntimeError('Insufficient versioned historical news in at least one Train prefix. Obtain a consistent archived/scored snapshot with independent provenance before registering; never backdate actual scoring timestamps.')
    audit['train_prefix_article_counts']=counts
    preflight=preflight_train_coverage(dev_paths,bar_convention,a,DEV_BEGIN)
    return dict(protocol='V15_paired_sentiment_WFE',created_utc=utc_now(),dev_paths=list(ih),development_sha256={**ih,str(npth):expected_news_sha,str(prep_path):sha(prep_path),prep['source_path']:prep['source_sha256']},development_begin=str(DEV_BEGIN),price_common_range=pr,development_preflight=preflight,news_preparation_audit=prep,news_path=str(npth),news_config=news_cfg,news_registration_audit=audit,news_live_log_start=str(local_now().normalize()+pd.Timedelta(days=1)),development_end_exclusive=str(DEV_END),historical_previously_seen=True,outer_bounds=OUTER_BOUNDS,final_bounds=FINAL_BOUNDS,test_start=str(start),test_end_exclusive=str(start+pd.Timedelta(days=91)),horizons=HORIZONS,arms=ARMS,families=FAMILIES,grid=GRID,epochs=MAX_EPOCHS,patience=PATIENCE,seed=SEED,rf_trees=RF_TREES,rf_profiles=PROFILE_SIZE,sentiment_profile_size=SENT_COUNT,policies=POLICIES,cost_config=COST_CONFIG,policy_alpha=POLICY_ALPHA,test_alpha=TEST_ALPHA,bootstrap_reps=BOOT_REPS,block_days=BLOCK_DAYS,bar_convention=bar_convention,dev_unadjusted_confirmed=bool(confirm_dev_unadjusted),engine_sha256=engine_digest(),environment=environment(),note='All historical data is development. Matched price controls, two equal-budget arms. Arm/winner by Rank error only. Replay is NOT proof of historical availability. Future requires actual contemporaneous news logs, same FiNTA revision/precision/recipe and independent custody. WFE is descriptive, never selection or pass gate.')


def register(run_dir,dev_paths,news_path,news_mode='replay',revision='',precision='',bar_convention='bar_start',confirm_dev_unadjusted=False,expected_news_sha=NEWS_HASH,prep_receipt=None):
    run=Path(run_dir).resolve(); run.mkdir(parents=True,exist_ok=True)
    if (run/'registration.json').exists():
        raise RuntimeError('Run is already registered. Use its independently recorded SHA and DEVELOP; never overwrite. New protocol requires a new run ID.')
    if any(run.iterdir()): raise RuntimeError('Run contains prior artifacts. Do not overwrite preregistration.')
    start=local_now().normalize()+pd.Timedelta(days=7)
    reg=registry_payload(dev_paths,news_path,news_mode,revision,precision,bar_convention,confirm_dev_unadjusted,start,expected_news_sha,prep_receipt)
    exclusive_json(run/'registration.json',reg); shutil.copy2(__file__,run/'vn30_v15_engine.py')
    (run/'environment.txt').write_text('\n'.join(f'{k}=={v}' for k,v in reg['environment'].items())+'\n',encoding='utf-8')
    digest=sha(run/'registration.json'); print('REGISTRATION SHA256:',digest,'\nForward window:',reg['test_start'],'to',reg['test_end_exclusive'],'exclusive. Send registration + engine + digest to reviewer BEFORE DEVELOP. Start immutable live news log now.')
    print('Pinned news configuration:',reg['news_config']); print('Required actual news coverage begins:',reg['news_live_log_start'],'Vietnam time. Start logging before this boundary.'); return reg


def check_reg(run,expected_registration):
    p=run/'registration.json'
    if not expected_registration or sha(p)!=expected_registration.strip().lower(): raise RuntimeError('Independent registration digest required')
    reg=read_json(p)
    if reg['protocol']!='V15_paired_sentiment_WFE' or reg['engine_sha256']!=engine_digest() or sha(run/'vn30_v15_engine.py')!=reg['engine_sha256'] or reg['environment']!=environment(): raise RuntimeError('Registered engine or environment changed')
    assert_hashes(reg['development_sha256'])
    global DEV_BEGIN
    DEV_BEGIN=pd.Timestamp(reg['development_begin'])
    if DEV_BEGIN!=pd.Timestamp(reg['price_common_range']['first_common_bar']): raise RuntimeError('Inconsistent Train start')
    return reg


def ensure_profiles(h,meta,split,f,spec,hd):
    paths=[hd/a for a in ARMS]
    for p in paths: p.mkdir(parents=True,exist_ok=True)
    pf=hd/'paired_profiles.json'
    if pf.exists():
        s=read_json(pf)
        for name,digest in s['audit_sha256'].items():
            if sha(hd/name)!=digest: raise RuntimeError('Paired RF/profile audit changed')
        return s['profiles']
    if any((p/'locked_selection.json').exists() for p in paths): raise RuntimeError('Missing original paired RF manifest')
    p,q=paired_profiles(h,meta,split,f,spec,*paths); profiles=dict(zip(ARMS,(p,q)))
    audit={f'{a}/{n}':sha(hd/a/n) for a in ARMS for n in ('rf_fold_importance.csv','rf_stability_rank.csv','feature_profiles.csv')}
    exclusive_json(pf,dict(profiles=profiles,audit_sha256=audit)); return profiles


def write_deployment(run,reg,selected):
    # Frozen package includes only selected inference artifacts; both branch winners stay in final/Hxx.
    # No Test results enter this package or selection.
    dep=run/'deployment'; dep.mkdir(exist_ok=True)
    for n in ('vn30_v15_engine.py','registration.json','environment.txt'): shutil.copy2(run/n,dep/n)
    (dep/'requirements.txt').write_text((run/'environment.txt').read_text()+'ipython\n',encoding='utf-8')
    if reg.get('news_preparation_audit',{}).get('versions'):
        (dep/'requirements_finta.txt').write_text(''.join(f'{k}=={v}\n' for k,v in reg['news_preparation_audit']['versions'].items()),encoding='utf-8')
    for h,arm in selected.items():
        dst=dep/h; dst.mkdir(exist_ok=True); src=run/'final'/h/arm
        for n in ('winner_bundle.joblib','locked_selection.json','feature_profiles.csv','rf_stability_rank.csv'): shutil.copy2(src/n,dst/n)
        shutil.copy2(run/'final'/h/'selected_arm.json',dst/'selected_arm.json')
    # Readme and minimal CLI are included in the exact freeze manifest.
    (dep/'predict_latest.py').write_text('''import argparse,json\nfrom vn30_v15_engine import infer_latest\np=argparse.ArgumentParser()\np.add_argument('--package',default='.')\np.add_argument('--manifest-sha',required=True)\np.add_argument('--horizon',choices=['H05','H30','H60'],required=True)\np.add_argument('--spot',required=True)\np.add_argument('--futures',required=True)\np.add_argument('--decision',required=True)\np.add_argument('--news',default=None)\np.add_argument('--news-log-start',default=None)\na=p.parse_args()\nprint(json.dumps(infer_latest(a.package,a.manifest_sha,a.horizon,a.spot,a.futures,a.decision,a.news,a.news_log_start),ensure_ascii=False,indent=2))\n''',encoding='utf-8')
    (dep/'README.txt').write_text('''VN30 frozen PAPER / RESEARCH inference package. No automatic order execution.\nInstall exact recorded dependencies (Python and Torch environment may require platform-specific wheels).\nUse only trusted joblib files; loading untrusted pickle/joblib is unsafe.\nRecord PACKAGE_MANIFEST_SHA256 externally at the same time as FREEZE_SHA256.\nUse real completed 5m bars only, with raw actual monthly contract code. Include at least 65 completed prior sessions plus current session for daily indicators and lookback. No future candles.\nIf selected arm uses sentiment, supply contemporaneously collected and scored article log, with the registered FiNTA revision/precision/recipe and actual timestamps. The prediction function consumes scores, not raw articles. An upstream collector and FiNTA scorer must run separately.\nUse the same market-data conventions, preprocessing, and cost assumptions as research.\nExample: python predict_latest.py --package . --manifest-sha <external SHA> --horizon H05 --spot spot.csv --futures futures.csv --decision "2027-04-01 10:00" --news live_news.csv --news-log-start "2026-12-14 00:00"\nReturns log returns, spot forecast, futures close proxy, fixed-schedule BUY/HOLD/SELL signal and hurdle; no entry price or future returns are used. A next-open fill is unknown at decision time.\nDo not use the pre-Test package to issue live orders. Forward Test stays untouched and is evaluated by custodian. No fallback winner on Test.\n''',encoding='utf-8')
    files={str(p.relative_to(dep)):sha(p) for p in sorted(dep.rglob('*')) if p.is_file() and p.name not in ('package_manifest.json','PACKAGE_MANIFEST_SHA256.txt')}
    save_json(dict(protocol='V15',selected=selected,registration_sha256=sha(dep/'registration.json'),artifacts=files),dep/'package_manifest.json')
    digest=sha(dep/'package_manifest.json'); (dep/'PACKAGE_MANIFEST_SHA256.txt').write_text(digest+'\n'); return digest


def _develop_inner(run_dir,expected_registration):
    run=Path(run_dir).resolve(); reg=check_reg(run,expected_registration)
    if (run/'frozen_manifest.json').exists() or (run/'test_started.json').exists(): raise RuntimeError('Frozen run cannot be selected again')
    if local_now()>=pd.Timestamp(reg['test_start']): raise RuntimeError('Missed predeclared freeze deadline; no Test access.')
    global ROOT_OUT
    ROOT_OUT=run; seed_all(); spot,fut=read_prices(reg['dev_paths'],None,DEV_END,reg['bar_convention']); news,na=load_news(reg['news_path'],reg['news_config'],reg['news_config']['dev_mode'],end=DEV_END)
    save_json(na,run/'development_news_audit.json')
    if PRICE_AUDIT: write_csv(pd.concat(PRICE_AUDIT,ignore_index=True),run/'development_price_audit.csv')
    outer_rows=[]; outer_fc=[]; wf=[]; ablation=[]; ablation_daily=[]; locks={}; final_chosen={}; final_rows=[]
    for fold,dates in list(OUTER_BOUNDS.items())+[('final',FINAL_BOUNDS)]:
        print('DEVELOP phase:',fold,'| Train starts:',DEV_BEGIN,flush=True)
        bb=bounds_for(dates); tune_end=bb['Tune'][1]; fd=run/fold; fd.mkdir(exist_ok=True)
        # Model-selection phase sees only prefix ending at Tune; labels are purged by Target_Date.
        s=spot.loc[spot.Bar_Start<tune_end].reset_index(drop=True); q=fut.loc[fut.Bar_Start<tune_end].reset_index(drop=True)
        ns=news.loc[news.available<tune_end].copy(); ROOT_OUT=fd; f,spec=features_both(s,q,ns); metas=build_all_samples(s,q,LOOKBACK)
        tune_days=pd.DatetimeIndex(s.loc[(s.Decision_Time>=bb['Tune'][0])&(s.Decision_Time<bb['Tune'][1]),'TradeDate'].unique()).sort_values()
        fold_locks={}; selections={}
        for h,meta in metas.items():
            splits=index_split(meta,{k:v for k,v in bb.items() if k!='Outer'}); hd=fd/h; hd.mkdir(exist_ok=True)
            write_csv(pd.DataFrame([dict(split=k,n=len(ix),first_decision=meta.Decision_Time.iloc[ix].min(),last_target=meta.Target_Date.iloc[ix].max()) for k,ix in splits.items()]),hd/'split_audit.csv')
            profiles=ensure_profiles(h,meta,splits,f,spec,hd); ll={}
            for arm in ARMS:
                od=hd/arm; l=fit_select(h,meta,f,spec,splits,od,tune_days,profiles=profiles[arm]); ll[arm]=l
            chosen=choose_arm(ll); selection=dict(horizon=h,selected_arm=chosen,rank_scores={a:ll[a]['rank_score'] for a in ARMS},rule='lowest Rank forecast error; price-only wins tie; no Tune/Outer/WFE/Test selection')
            selp=hd/'selected_arm.json'
            if selp.exists():
                if read_json(selp)!=selection: raise RuntimeError('Selected arm changed')
            else: exclusive_json(selp,selection)
            fold_locks[h]=ll; selections[h]=chosen
            if fold=='final':
                final_chosen[h]=chosen
                locks[h]=dict(selected_arm=chosen,selection_sha256=sha(selp),arms={a:dict(lock_sha256=sha(hd/a/'locked_selection.json'),bundle_sha256=ll[a]['bundle_sha256']) for a in ARMS})
                for a in ARMS:
                    l=ll[a]; final_rows.append(dict(horizon=h,arm=a,selected=(a==chosen),model=l['model'],trial=l['trial'],rank_score=l['rank_score'],policy=l['policy']['name'],status=l['status'],tune_pnl=l['tune']['net_pnl_vnd'],tune_sharpe=l['tune']['daily_sharpe'],tune_return_pct=l['tune']['return_pct'],tune_trades=l['tune']['trades'],tune_drawdown_pct=l['tune']['max_dd_pct'],tune_win_rate=l['tune']['win_rate'],tune_profit_factor=l['tune']['profit_factor'],lookback=l['lookback'],n_features=len(l['feature_names'])))
        if fold!='final':
            # All six winners and three selection decisions are locked before the outer block.
            a,b=bb['Outer']; so=spot.loc[spot.Bar_Start<b].reset_index(drop=True); qo=fut.loc[fut.Bar_Start<b].reset_index(drop=True)
            outer_audit=fd/'outer_sample_audit'; outer_audit.mkdir(exist_ok=True); ROOT_OUT=outer_audit
            fo,_=features_both(so,qo,news.loc[news.available<b]); mo=build_all_samples(so,qo,LOOKBACK)
            days=pd.DatetimeIndex(so.loc[(so.Decision_Time>=a)&(so.Decision_Time<b),'TradeDate'].unique()).sort_values()
            for h,meta in mo.items():
                hd=fd/h; sub=meta.loc[(meta.Decision_Time>=a)&(meta.Target_Date<b)]; frames={}; metrics={}
                for arm in ARMS:
                    od=hd/arm; l=fold_locks[h][arm]; bundle=joblib.load(od/'winner_bundle.joblib'); rr,fc=evaluate_locked(h,bundle,l,fo,sub,days,od,'outer')
                    rr=dict(fold=fold,arm=arm,selected=(arm==selections[h]),expected_days=len(days),**rr); metrics[arm]=rr; outer_rows.append(rr); outer_fc.extend([dict(fold=fold,arm=arm,selected=(arm==selections[h]),**x) for x in fc])
                    frames[arm]=pd.read_csv(od/'outer_predictions.csv',parse_dates=['Decision_Time','Target_Date']); w=wfe_row(h,fold,arm,l['tune']['net_pnl_vnd'],l['tune_expected_days'],rr['net_pnl_vnd'],len(days),l['tune']['trades'],rr['trades']); w.update(model=l['model'],trial=l['trial'],policy=l['policy']['name'],selected=(arm==selections[h])); wf.append(w)
                    if arm==selections[h]: wf.append({**w,'arm':'selected_pipeline'})
                row,day=paired_result(h,fold,frames,days,strict=False); row=paired_backtest_row(row,metrics); ablation.append(row); ablation_daily.extend(dict(horizon=h,fold=fold,date=d,improvement_bps=float(v)) for d,v in day.items())
        del f,metas; gc.collect()
    write_csv(pd.DataFrame(outer_rows),run/'outer_all_backtest.csv'); write_csv(pd.DataFrame(outer_fc),run/'outer_all_forecast.csv')
    write_csv(pd.DataFrame(wf),run/'wfe_by_fold.csv'); write_csv(pd.DataFrame(pooled_wfe(wf)),run/'wfe_pooled.csv')
    write_csv(pd.DataFrame(ablation),run/'outer_sentiment_ablation.csv'); write_csv(pd.DataFrame(ablation_daily),run/'outer_sentiment_daily.csv')
    write_csv(pd.DataFrame(final_rows),run/'final_all_arms.csv'); write_csv(pd.DataFrame([x for x in final_rows if x['selected']]),run/'final_selected_models.csv')
    if local_now()>=pd.Timestamp(reg['test_start']): raise RuntimeError('Training completed after predeclared Test start. No prospective freeze.')
    assert_hashes(reg['development_sha256']); dep_sha=write_deployment(run,reg,final_chosen)
    if local_now()>=pd.Timestamp(reg['test_start']): raise RuntimeError('Package completed after Test start.')
    files={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file() and p.name not in ('frozen_manifest.json','FREEZE_SHA256.txt','development.running')}
    m=dict(locked_utc=utc_now(),locked_vietnam=str(local_now()),registration_sha256=expected_registration,test_start=reg['test_start'],test_end_exclusive=reg['test_end_exclusive'],locks=locks,deployment_manifest_sha256=dep_sha,artifacts=files)
    exclusive_json(run/'frozen_manifest.json',m); digest=sha(run/'frozen_manifest.json'); (run/'FREEZE_SHA256.txt').write_text(digest+'\n')
    print('FROZEN:',digest,'\nDEPLOYMENT:',dep_sha,'\nRecord both independently BEFORE',reg['test_start']); display(pd.DataFrame([x for x in final_rows if x['selected']])); return m


def develop(run_dir,expected_registration,recover_interrupted=False):
    run=Path(run_dir).resolve(); reg=check_reg(run,expected_registration)
    if (run/'frozen_manifest.json').exists() or (run/'test_started.json').exists() or local_now()>=pd.Timestamp(reg['test_start']): raise RuntimeError('Run frozen, Test opened, or registration deadline passed')
    marker=run/'development.running'
    if marker.exists():
        if not recover_interrupted: raise RuntimeError('Development marker exists. If old runtime is definitely stopped, reviewer logs interruption and sets RESUME_INTERRUPTED_DEVELOP=True; never do this on a concurrent run.')
        recovery=run/('development_interruption_'+str(time.time_ns())+'.json')
        exclusive_json(recovery,dict(recovered_utc=utc_now(),prior_marker=read_json(marker),registration_sha256=expected_registration,reason='Operator confirms previous runtime stopped; identical registered configurations only'))
        marker.unlink()
    exclusive_json(marker,dict(pid=os.getpid(),started_utc=utc_now()))
    try:
        if not (run/'development_started.json').exists(): exclusive_json(run/'development_started.json',dict(started_utc=utc_now(),registration_sha256=expected_registration))
        return _develop_inner(run,expected_registration)
    finally: marker.unlink(missing_ok=True)

# === Independent custodian phase: one-shot evaluation only after freeze and end date ===
def verify_frozen(run,expected_registration,expected_freeze):
    reg=check_reg(run,expected_registration); fp=run/'frozen_manifest.json'
    if not expected_freeze or sha(fp)!=expected_freeze.strip().lower(): raise RuntimeError('Independently recorded freeze digest required')
    m=read_json(fp)
    if m['registration_sha256']!=expected_registration or m['test_start']!=reg['test_start'] or m['test_end_exclusive']!=reg['test_end_exclusive']: raise RuntimeError('Registration/freeze mismatch')
    if pd.Timestamp(m['locked_vietnam'])>=pd.Timestamp(reg['test_start']): raise RuntimeError('Freeze after Test began')
    if set(m['locks'])!=set(HORIZONS): raise RuntimeError('All horizons must be frozen')
    for path,digest in m['artifacts'].items():
        p=(run/path).resolve()
        if not p.is_relative_to(run) or not p.is_file() or sha(p)!=digest: raise RuntimeError(f'Frozen artifact changed: {path}')
    for h,z in m['locks'].items():
        hd=run/'final'/h
        if sha(hd/'selected_arm.json')!=z['selection_sha256'] or set(z['arms'])!=set(ARMS): raise RuntimeError('Selected arm or branch list changed')
        for arm,k in z['arms'].items():
            if sha(hd/arm/'locked_selection.json')!=k['lock_sha256'] or sha(hd/arm/'winner_bundle.joblib')!=k['bundle_sha256']: raise RuntimeError('Locked model changed')
    if sha(run/'deployment'/'package_manifest.json')!=m['deployment_manifest_sha256']: raise RuntimeError('Deployment manifest changed')
    return reg,m


def check_receipt(receipt,expected_registration,expected_freeze,reg):
    # Independent reviewer supplies this receipt; verify timestamps against external records.
    r=read_json(receipt); t=pd.Timestamp(r['freeze_received_at_utc']); t0=pd.Timestamp(r['registration_received_at_utc'])
    if t.tzinfo is None or t0.tzinfo is None: raise ValueError('Receipt times must include timezone')
    start=pd.Timestamp(reg['test_start']).tz_localize(TZ)
    if r.get('registration_sha256')!=expected_registration or r.get('freeze_sha256')!=expected_freeze or not (t0<=t<start): raise RuntimeError('Reviewer receipt does not establish pre-Test lock')
    if t0<pd.Timestamp(reg['created_utc']): raise RuntimeError('Receipt predates registration creation')
    if r.get('custodian_confirms_no_developer_test_access') is not True or r.get('custodian_confirms_no_prior_attempt_on_interval') is not True: raise RuntimeError('Independent custody / no prior attempt must be attested')
    if r.get('forward_unadjusted_confirmed') is not True or r.get('calendar_and_roll_schedule_verified') is not True: raise RuntimeError('Raw monthly contract data and calendar require independent verification')
    return r


def expected_bars(days):
    offsets=[]
    for st,en in SESSIONS:
        a=int(st[:2])*60+int(st[3:]); b=int(en[:2])*60+int(en[3:]); offsets.extend(range(a,b,5))
    return pd.DatetimeIndex([pd.Timestamp(d)+pd.Timedelta(minutes=m) for d in days for m in offsets])


def validate_calendar_and_bars(sp,fu,calendar_path,start,end):
    cal=pd.read_csv(calendar_path,encoding='utf-8-sig',dtype={'contract':str})
    if not {'date','contract'}<=set(cal): raise ValueError('calendar CSV requires date, contract')
    cal['date']=parse_series(cal.date).dt.normalize(); cal['contract']=cal.contract.astype('string').str.strip()
    if cal.date.isna().any() or cal.date.duplicated().any() or cal.contract.isna().any() or cal.contract.eq('').any(): raise RuntimeError('Invalid calendar / contract schedule')
    cal=cal.sort_values('date')
    if (cal.date<DEV_END).any() or (cal.date>=end).any(): raise RuntimeError('Calendar must cover only post-development bridge + Test')
    if cal.contract.str.upper().isin(['VN30F1M','F1M','__UNKNOWN__','VN30','FUTURES']).any(): raise RuntimeError('Generic front-month proxy is not an actual monthly contract')
    days=pd.DatetimeIndex(cal.date); test_days=days[(days>=start)&(days<end)]
    if len(test_days)<45 or test_days.min()>start+pd.Timedelta(days=7) or test_days.max()<end-pd.Timedelta(days=7): raise RuntimeError('Test period incomplete or fewer than 45 expected sessions')
    if days.min()>DEV_END+pd.Timedelta(days=7): raise RuntimeError('Bridge history incomplete')
    if cal.loc[cal.date>=start,'contract'].nunique()<2: raise RuntimeError('91-day Test must contain actual monthly contract rollovers')
    expected=expected_bars(days)
    # Fail entire evaluation for missing expected observations, not selected complete cases.
    for label,df in [('spot',sp),('futures',fu)]:
        ix=pd.DatetimeIndex(df.Bar_Start); missing=expected.difference(ix)
        actual_days=pd.DatetimeIndex(df.Bar_Start.dt.normalize().unique()); extra=actual_days.difference(days)
        if len(missing) or len(extra): raise RuntimeError(f'{label}: {len(missing)} missing expected bars, {len(extra)} unexpected days; no Test metrics issued')
    codes=fu.set_index('Bar_Start').loc[expected].Contract.astype('string').str.strip(); declared=cal.set_index('date').contract.reindex(expected.normalize()).to_numpy()
    if codes.isna().any() or not np.array_equal(codes.to_numpy(),declared): raise RuntimeError('Futures monthly contract differs from verified schedule')
    return test_days,dict(bridge_and_test_days=len(days),test_days=len(test_days),expected_bars=len(expected),contract_codes=sorted(cal.contract.unique().tolist()),complete=True)


def decision_universe(spot,fut,days,h):
    dec=slots_for_days(days,h,all_decisions=True); anchor=dec-pd.Timedelta(minutes=5); tar=dec+pd.Timedelta(minutes=HORIZONS[h]*5)
    si=pd.DatetimeIndex(spot.Bar_Start); fi=pd.DatetimeIndex(fut.Bar_Start); aa=si.get_indexer(anchor); fa=fi.get_indexer(anchor)
    if (aa<LOOKBACK-1).any() or (fa<0).any(): raise RuntimeError('Missing decision-time history/reference')
    # Only completed bars and known clock. No entry, exit or actual-return fields.
    return pd.DataFrame(dict(Anchor_Index=aa,Anchor_Date=anchor,Decision_Time=dec,Target_Date=tar,Anchor_Close=spot.Close.iloc[aa].to_numpy(),F1M_Ref_Close=fut.Close.iloc[fa].to_numpy(),Contract=fut.Contract.iloc[fa].astype(str).to_numpy()))


def attach_outcomes(decisions,spot,fut):
    p=decisions.copy(); start=pd.DatetimeIndex(p.Decision_Time); last=pd.DatetimeIndex(p.Target_Date)-pd.Timedelta(minutes=5)
    a=pd.DatetimeIndex(spot.Bar_Start).get_indexer(last); e=pd.DatetimeIndex(fut.Bar_Start).get_indexer(start); x=pd.DatetimeIndex(fut.Bar_Start).get_indexer(last)
    if (np.r_[a,e,x]<0).any(): raise RuntimeError('Outcome missing: no partial Test score')
    ce=fut.Contract.iloc[e].astype(str).to_numpy(); cx=fut.Contract.iloc[x].astype(str).to_numpy()
    if not np.array_equal(ce,cx) or not np.array_equal(ce,p.Contract.to_numpy()): raise RuntimeError('Contract changed inside decision window')
    p['Target_Close']=spot.Close.iloc[a].to_numpy(); p['F1M_Entry_Open']=fut.Open.iloc[e].to_numpy(); p['F1M_Exit_Close']=fut.Close.iloc[x].to_numpy(); p['Actual_Spot_Log_Return']=np.log(p.Target_Close/p.Anchor_Close); p['Actual_F1M_Log_Return']=np.log(p.F1M_Exit_Close/p.F1M_Entry_Open)
    return make_forecast_df(p,p[PCOL].to_numpy())



def evaluate_forward(run_dir,expected_registration,expected_freeze,receipt_path,forward_spot,forward_futures,calendar_path,forward_news):
    run=Path(run_dir).resolve(); reg,m=verify_frozen(run,expected_registration,expected_freeze); st=pd.Timestamp(reg['test_start']); en=pd.Timestamp(reg['test_end_exclusive'])
    complete=run/'test_completed.json'; started=run/'test_started.json'
    if complete.exists():
        c=read_json(complete)
        if c['freeze_sha256']!=expected_freeze: raise RuntimeError('Completed freeze mismatch')
        for n,d in c['report_sha256'].items():
            if sha(run/n)!=d: raise RuntimeError('Completed report changed')
        return pd.read_csv(run/'forward_all_results.csv')
    if started.exists(): raise RuntimeError('Test already opened or interrupted. Reviewer must audit. Never delete marker, switch model or retry after seeing results.')
    if local_now()<en: raise RuntimeError(f'Test window not complete; no Test bytes read. Evaluation permitted after {en} Vietnam time.')
    receipt=check_receipt(receipt_path,expected_registration,expected_freeze,reg)
    if pd.Timestamp(receipt['freeze_received_at_utc'])<pd.Timestamp(m['locked_utc']): raise RuntimeError('Receipt predates freeze')
    if pd.Timestamp(receipt['registration_received_at_utc'])>pd.Timestamp(read_json(run/'development_started.json')['started_utc']): raise RuntimeError('Registration receipt recorded after development started')
    # External, contemporaneous ingestion/scoring logs, not a backdated archive. Attestation alone is not cryptographic proof.
    for flag in ('live_news_log_complete','news_timestamps_contemporaneous','same_finta_revision_precision_recipe','scorer_frozen_before_test','no_forward_data_used_to_train_scorer'):
        if receipt.get(flag) is not True: raise RuntimeError('Missing independent news provenance attestation: '+flag)
    if receipt.get('finta_revision')!=reg['news_config']['revision'] or receipt.get('finta_precision')!=reg['news_config']['precision'] or receipt.get('finta_recipe')!=reg['news_config']['recipe']: raise RuntimeError('Scorer differs from preregistered configuration')
    log_start=pd.Timestamp(reg['news_live_log_start'])
    rs=parse_time(receipt['live_news_log_start']); re_=parse_time(receipt['live_news_log_end_exclusive'])
    if pd.isna(rs) or pd.isna(re_) or rs>log_start or re_<en: raise RuntimeError('News log coverage not attested for full registered interval')
    paths=[Path(x).resolve() for x in (forward_spot,forward_futures,calendar_path,forward_news)]
    if len(set(paths))!=4 or any(str(p) in reg['development_sha256'] or not p.is_file() for p in paths): raise RuntimeError('Separate raw future prices, verified calendar and live news log required')
    # Irreversible marker BEFORE reading or hashing Test bytes.
    exclusive_json(started,dict(started_utc=utc_now(),freeze_sha256=expected_freeze,registration_sha256=expected_registration,receipt=receipt))
    od=run/'forward_audit'; od.mkdir(exist_ok=False); hh=hashes(paths); save_json(hh,od/'input_sha256.json')
    ds,df=read_prices(reg['dev_paths'],None,DEV_END,reg['bar_convention']); sp,fu=read_prices(paths[:2],DEV_END,en,reg['bar_convention'])
    days,coverage=validate_calendar_and_bars(sp,fu,paths[2],st,en); save_json(coverage,od/'coverage.json')
    if PRICE_AUDIT: write_csv(pd.concat(PRICE_AUDIT,ignore_index=True),od/'price_audit.csv')
    news,na=load_news(paths[3],reg['news_config'],'forward',end=en)
    news=news.loc[news.available>=log_start].copy(); save_json({**na,'rows_after_log_start':len(news),'log_start':str(log_start)},od/'news_availability_audit.json')
    spot=pd.concat([ds,sp],ignore_index=True); fut=pd.concat([df,fu],ignore_index=True)
    for q in (spot,fut):
        if not q.Bar_Start.is_unique or not q.Bar_Start.is_monotonic_increasing: raise RuntimeError('Non-unique history/Test timestamps')
    # No development-replay news in the forward feature pipeline. Bridge warmup must be covered by ACTUAL news log.
    first=decision_universe(spot,fut,days[:1],'H05').Anchor_Index.min(); warm=spot.Decision_Time.iloc[int(first)-LOOKBACK+1]-pd.Timedelta(hours=8)
    if warm<log_start: raise RuntimeError('Not enough contemporaneous news history for all lookbacks; do not issue partial Test score')
    f,_=features_both(spot,fut,news)
    for day in (days[0],days[len(days)//2],days[-1]):
        cutoff=day+pd.Timedelta(hours=10,minutes=20); ss=spot.loc[spot.Decision_Time<=cutoff].reset_index(drop=True); qq=fut.loc[fut.Bar_Start+pd.Timedelta(minutes=5)<=cutoff].reset_index(drop=True)
        pf,_=features_both(ss,qq,news.loc[news.available<cutoff]); np.testing.assert_allclose(f.iloc[:len(pf)].to_numpy(float),pf.to_numpy(float),rtol=1e-6,atol=1e-8,equal_nan=True)
    raw={}; locks={}; seals={}
    # Seal all SIX predictions before joining any outcome, and never switch selected arm.
    for h in HORIZONS:
        for arm in ARMS:
            d=run/'final'/h/arm; lock=read_json(d/'locked_selection.json'); b=joblib.load(d/'winner_bundle.joblib'); hd=od/h/arm; hd.mkdir(parents=True,exist_ok=False)
            p=decision_universe(spot,fut,days,h); p[PCOL]=predict_raw(b,f,p.Anchor_Index); p['Predicted_Futures_Close_Proxy']=p.F1M_Ref_Close*np.exp(p.Predicted_F1M_Log_Return)
            write_csv(p,hd/'predictions_before_labels.csv'); k=(h,arm); raw[k]=p; locks[k]=lock; seals[f'{h}/{arm}']=sha(hd/'predictions_before_labels.csv')
    save_json(seals,od/'predictions_seal.json')
    rows=[]; forecasts=[]; stress_rows=[]; daily=[]; ablation=[]; ablation_daily=[]; wf=[]
    for h in HORIZONS:
        frames={}; metrics={}; selected=m['locks'][h]['selected_arm']
        for arm in ARMS:
            hd=od/h/arm; lock=locks[h,arm]; p=attach_outcomes(raw[h,arm],spot,fut); frames[arm]=p
            forecasts.extend([dict(arm=arm,selected=(arm==selected),**x) for x in save_forecasts(p,hd,'forward',h)])
            trade_p=p.loc[schedule_mask(p.Decision_Time,h)].copy(); mm,z=fixed_backtest(trade_p,lock['policy'],lock['resid_bps']); metrics[arm]=mm; write_csv(z,hd/'forward_trades.csv')
            dp=daily_pnl(z,days); ci=block_interval(dp,TEST_ALPHA); daily.extend([dict(horizon=h,arm=arm,selected=(arm==selected),date=d,net_pnl_vnd=v) for d,v in zip(days,dp)])
            ss={}
            for tick in (0,1,2,3):
                stress,_=fixed_backtest(trade_p,lock['policy'],lock['resid_bps'],tick); ss[tick]=stress['net_pnl_vnd']; stress_rows.append(dict(horizon=h,arm=arm,selected=(arm==selected),slippage_ticks_per_side=tick,**stress))
            improvement=(p.Actual_F1M_Log_Return.abs()-(p.Actual_F1M_Log_Return-p.Predicted_F1M_Log_Return).abs())*1e4
            idaily=improvement.groupby(p.Decision_Time.dt.normalize()).mean().reindex(days).to_numpy(); fci=block_interval(idaily,TEST_ALPHA)
            gate=bool(lock['status']=='TRADE_ENABLED' and mm['trades']>=MIN_TRADES[h][2] and mm['net_pnl_vnd']>0 and mm['daily_sharpe']>0 and mm['max_dd_pct']>=-MAX_DD_PCT and ss[2]>0 and ci['lcb_vnd_per_day'] is not None and ci['lcb_vnd_per_day']>0)
            verified=bool(reg['dev_unadjusted_confirmed'] and receipt['forward_unadjusted_confirmed'] and receipt['calendar_and_roll_schedule_verified'])
            status='DIAGNOSTIC_OTHER_ARM' if arm!=selected else ('HOLD_ONLY' if lock['status']=='HOLD_ONLY' else ('EVIDENCE_POSITIVE' if gate and verified else ('DIAGNOSTIC_DATA_UNVERIFIED' if gate else 'INSUFFICIENT_EVIDENCE')))
            rows.append(dict(horizon=h,arm=arm,selected=(arm==selected),model=lock['model'],trial=lock['trial'],policy=lock['policy']['name'],status=status,positive_after_cost=bool(mm['net_pnl_vnd']>0),data_provenance_attested=verified,development_news_mode=reg['news_config']['dev_mode'],stress_2tick_pnl=ss[2],futures_mae_improvement_daily_bps=float(idaily.mean()),futures_improvement_lcb_bps=fci['lcb_vnd_per_day'],**ci,**mm))
            w=wfe_row(h,'forward_vs_final_tune',arm,lock['tune']['net_pnl_vnd'],lock['tune_expected_days'],mm['net_pnl_vnd'],len(days),lock['tune']['trades'],mm['trades']); w.update(model=lock['model'],trial=lock['trial'],policy=lock['policy']['name'],selected=(arm==selected)); wf.append(w)
        row,day=paired_result(h,'forward',frames,days,strict=True); row=paired_backtest_row(row,metrics); row['interpretation']='confirmatory forecast comparison under independently attested contemporaneous scoring; trading delta descriptive'; ablation.append(row); ablation_daily.extend(dict(horizon=h,date=d,improvement_bps=float(v)) for d,v in day.items())
    tables={'forward_all_results.csv':rows,'forward_all_forecast.csv':forecasts,'forward_all_slippage.csv':stress_rows,'forward_all_daily_pnl.csv':daily,'forward_sentiment_ablation.csv':ablation,'forward_sentiment_daily.csv':ablation_daily,'forward_wfe.csv':wf}
    for n,z in tables.items(): write_csv(pd.DataFrame(z),run/n)
    assert_hashes(hh); verify_frozen(run,expected_registration,expected_freeze)
    report_files=[p for p in od.rglob('*') if p.is_file()]+[run/n for n in tables]
    exclusive_json(complete,dict(completed_utc=utc_now(),freeze_sha256=expected_freeze,report_sha256={str(p.relative_to(run)):sha(p) for p in report_files})); result=pd.DataFrame(rows); display(result); return result


# ===== V15: deploy from frozen package, causal paper prediction only =====
def verify_package(package,expected_manifest):
    p=Path(package).resolve(); mpath=p/'package_manifest.json'
    if not expected_manifest or sha(mpath)!=expected_manifest.strip().lower(): raise RuntimeError('Need independently recorded deployment manifest SHA256')
    m=read_json(mpath); reg=read_json(p/'registration.json')
    if m['registration_sha256']!=sha(p/'registration.json') or engine_digest()!=reg['engine_sha256']: raise RuntimeError('Inference engine / registration mismatch')
    if reg['environment']!=environment(): raise RuntimeError('Deployment environment differs; validate compatibility before deployment')
    for n,d in m['artifacts'].items():
        q=(p/n).resolve()
        if not q.is_relative_to(p) or not q.is_file() or sha(q)!=d: raise RuntimeError('Deployment file changed: '+n)
    return p,m,reg


def infer_latest(package,expected_manifest,h,spot_csv,futures_csv,decision,news_csv=None,news_log_start=None):
    p,m,reg=verify_package(package,expected_manifest)
    if h not in HORIZONS: raise ValueError('Invalid horizon')
    d=parse_time(decision)
    if pd.isna(d) or d.minute%5 or d.second or d.microsecond or d.nanosecond: raise ValueError('Decision must be an exact 5m Vietnam-local timestamp')
    lock=read_json(p/h/'locked_selection.json'); arm=m['selected'][h]
    if sha(p/h/'winner_bundle.joblib')!=lock['bundle_sha256']: raise RuntimeError('Wrong bundle')
    if d not in slots_for_days(pd.DatetimeIndex([d.normalize()]),h,all_decisions=True): raise ValueError('Outside eligible forecasting session')
    spot,fut=read_prices([spot_csv,futures_csv],None,d,reg['bar_convention']); last=d-pd.Timedelta(minutes=5)
    if spot.Bar_Start.max()!=last or fut.Bar_Start.max()!=last: raise RuntimeError('Latest completed bar must be synchronized, not stale or future')
    if spot.TradeDate.nunique()<65 or len(spot)<LOOKBACK: raise RuntimeError('Need at least 65 sessions of causal warmup for daily features')
    if not spot.Bar_Start.is_unique or not fut.Bar_Start.is_unique: raise RuntimeError('Duplicate bars')
    # Fail closed for missing scheduled history in recent lookback. Calendar completeness is an upstream obligation.
    hist=spot.iloc[-LOOKBACK:]; expected=expected_bars(pd.DatetimeIndex(hist.TradeDate.unique()).sort_values()); expected=expected[(expected>=hist.Bar_Start.iloc[0])&(expected<=last)]
    if len(expected.difference(pd.DatetimeIndex(spot.Bar_Start))) or len(expected.difference(pd.DatetimeIndex(fut.Bar_Start))): raise RuntimeError('Incomplete recent scheduled OHLCV history')
    contract=fut.Contract.iloc[-1]
    if pd.isna(contract) or str(contract).upper() in ('VN30F1M','F1M','VN30','FUTURES','__UNKNOWN__'): raise RuntimeError('Actual monthly futures contract code required')
    if arm=='price_sentiment':
        if not news_csv or not news_log_start: raise RuntimeError('Selected model needs timestamped FiNTA score log and coverage start')
        ls=parse_time(news_log_start)
        if pd.isna(ls) or ls>hist.Decision_Time.iloc[0]-pd.Timedelta(hours=8): raise RuntimeError('Insufficient real-time news warmup')
        news,_=load_news(news_csv,reg['news_config'],'live',end=d+pd.Timedelta(nanoseconds=1))
        f,_=features_both(spot,fut,news)
    else: f,_=price_features(spot,fut)
    b=joblib.load(p/h/'winner_bundle.joblib')
    if b['horizon']!=h or b['feature_names']!=lock['feature_names'] or b['model_family']!=lock['model']: raise RuntimeError('Bundle/lock mismatch')
    pred=predict_raw(b,f,[len(f)-1])[0]
    sref=float(spot.Close.iloc[-1]); ref=float(fut.Close.iloc[-1]); move=ref*np.expm1(pred[1]); cost=(2*FEE_PER_SIDE+PIT_RATE*VSDC_IM*ref*MULTIPLIER)/MULTIPLIER+2*SLIPPAGE_TICKS*TICK
    pol=lock['policy']; hi=cost+(pol.get('kb',0)*lock['resid_bps']+pol.get('bb',0))*ref/1e4; lo=cost+(pol.get('ks',0)*lock['resid_bps']+pol.get('bs',0))*ref/1e4
    sig=0
    if bool(schedule_mask(pd.Series([d]),h)[0]) and lock['status']=='TRADE_ENABLED' and pol['kind']!='flat':
        if move>hi and (pol['kind']!='agreement' or pred[0]>0): sig=1
        elif move< -lo and (pol['kind']!='agreement' or pred[0]<0): sig=-1
    return jsonable(dict(horizon=h,arm=arm,model=lock['model'],trial=lock['trial'],decision_time=d,target_time=d+pd.Timedelta(minutes=5*HORIZONS[h]),contract=str(contract),predicted_spot_log_return=float(pred[0]),predicted_futures_log_return=float(pred[1]),predicted_spot_close=float(sref*np.exp(pred[0])),predicted_futures_close_proxy=float(ref*np.exp(pred[1])),expected_move_points=float(move),buy_hurdle_points=float(hi),sell_hurdle_points=float(lo),raw_scheduled_signal={-1:'SELL',0:'HOLD',1:'BUY'}[sig],mode='PAPER_ONLY',note='Raw signal, not an executed trade. Actual next-open and final price unknown; position/margin/risk checks must be performed separately.'))

# ===== Optional live FiNTA scoring adapter (upstream crawler remains separate) =====
def score_live_batch(registration,raw_articles_csv,out_csv):
    """Append-only, contemporaneous score log. No retrospective records in forward evaluation."""
    reg=read_json(registration); cfg=reg['news_config']; dest=Path(out_csv)
    if dest.exists(): raise FileExistsError('Never overwrite live scoring batch')
    a=pd.read_csv(raw_articles_csv,encoding='utf-8-sig',low_memory=False)
    required={'url','title','clean_content','published_at','scraped_at'}
    if not required<=set(a): raise ValueError(f'Upstream collector needs {required-set(a)}')
    if a.empty: raise ValueError('Use independent heartbeat for zero-news batches')
    pub=parse_series(a.published_at); crawl=parse_series(a.scraped_at)
    if pub.isna().any() or crawl.isna().any() or (crawl<pub).any() or (crawl>local_now()).any(): raise ValueError('Invalid actual publication/crawl times')
    if a.url.map(canonical_article).eq('').any() or a.clean_content.map(text_norm).eq('').any(): raise ValueError('Missing stable URL/body')
    versions=scorer_versions(); expected=reg.get('news_preparation_audit',{}).get('versions')
    if expected and versions!=expected: raise RuntimeError('FiNTA software versions differ; install versions in preparation audit before live scoring')
    sc=PinnedScorer(cfg); texts=article_text(a); out=[]
    for i in range(0,len(a),SCORE_BATCH):
        batch=a.iloc[i:i+SCORE_BATCH]; p=sc.score(texts[i:i+SCORE_BATCH]); done=local_now()
        for j,(idx,r) in enumerate(batch.iterrows()):
            x=p[j]; available=max(pub.iloc[idx]+pd.Timedelta(minutes=cfg['delay_minutes']),crawl.iloc[idx],done)
            out.append(dict(url=r.url,article_id=str(r.get('article_id','')),field=str(r.get('field','')),published_at=pub.iloc[idx],scraped_at=crawl.iloc[idx],finta_scored_at=done,available_at_live_safe=available,finta_sentiment_score=float(x[0]-x[1]),finta_p_bullish=float(x[0]),finta_p_bearish=float(x[1]),finta_p_uncertainty=float(x[2]),finta_revision=cfg['revision'],finta_precision=cfg['precision'],finta_recipe=cfg['recipe'],scored_text_sha256=text_digests([texts[idx]])[0]))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf-8-sig',newline='') as f: pd.DataFrame(out).to_csv(f,index=False)
    exclusive_json(str(dest)+'.audit.json',dict(created_utc=utc_now(),registration_sha256=sha(registration),input_sha256=sha(raw_articles_csv),output_sha256=sha(dest),scorer=cfg,versions=versions,rows=len(out)))
    print('New live score batch:',dest,'rows',len(out)); return dest

def smoke_test():
    import tempfile
    global ROOT_OUT,DEVICE,RF_TREES,BOOT_REPS,DEV_BEGIN
    old=(DEVICE,RF_TREES,BOOT_REPS,DEV_BEGIN); DEVICE=torch.device('cpu'); RF_TREES=3; BOOT_REPS=300; DEV_BEGIN=pd.Timestamp('2025-01-01'); seed_all(42); torch.set_num_threads(2)
    try:
        for family in FAMILIES:
            cfg=config_from_params(family,GRID[0]); net=CLASSES[family](8,**cfg['model_config']); y=net(torch.randn(3,12,8)); assert y.shape==(3,2) and torch.isfinite(y).all(); y.square().mean().backward()
        with tempfile.TemporaryDirectory() as td:
            ROOT_OUT=Path(td); rng=np.random.default_rng(42); days=pd.bdate_range('2025-01-01',periods=120); stamps=expected_bars(days); n=len(stamps)
            def synth(base,contract=False):
                c=base+np.cumsum(rng.normal(0,.5,n)); o=c+rng.normal(0,.2,n); d=pd.DataFrame(dict(Bar_Start=stamps,Source_Timestamp=stamps,Open=o,High=np.maximum(c,o)+.5,Low=np.minimum(c,o)-.5,Close=c,Volume=rng.integers(100,1000,n)))
                if contract: d['Contract']='SYNTHETIC'
                else: d['Decision_Time']=d.Bar_Start+pd.Timedelta(minutes=5); d['TradeDate']=d.Bar_Start.dt.normalize()
                return d
            sp,fu=synth(1300),synth(1302,True); f,spec=price_features(sp,fu); cut=2000; pf,_=price_features(sp.iloc[:cut],fu.iloc[:cut]); np.testing.assert_allclose(f.iloc[:cut].to_numpy(float),pf.to_numpy(float),rtol=1e-6,atol=1e-8,equal_nan=True)
            s2=sp.copy(); q2=fu.copy(); s2.loc[cut:,'Close']*=1.1; q2.loc[cut:,'Close']*=1.1; ff,_=price_features(s2,q2); np.testing.assert_allclose(f.iloc[:cut].to_numpy(float),ff.iloc[:cut].to_numpy(float),rtol=1e-6,atol=1e-8,equal_nan=True)
            metas=build_all_samples(sp,fu,LOOKBACK); bd={k:(a,b) for k,a,b in zip(['Train','Val_ES','Rank','Cal','Tune'],[days[0],days[60],days[70],days[80],days[90]],[days[60],days[70],days[80],days[90],days[110]])}
            for h,meta in metas.items():
                split=index_split(meta,bd); assert meta.Target_Date.iloc[split['Train']].max()<meta.Decision_Time.iloc[split['Val_ES']].min()
                raw=decision_universe(sp,fu,days[110:115],h); raw[PCOL]=0.; lab=attach_outcomes(raw,sp,fu); assert len(lab)==len(raw) and (lab.Target_Date-lab.Decision_Time==pd.Timedelta(minutes=5*HORIZONS[h])).all()
                assert fixed_backtest(lab,FLAT_POLICY,0)[0]['net_pnl_vnd']==0
                altered=lab.copy(); altered['F1M_Entry_Open']*=1.01; altered['F1M_Exit_Close']*=.99
                assert np.array_equal(signal_rule(TradeData(lab,'adaptive'),POLICIES[0],0)[0],signal_rule(TradeData(altered,'adaptive'),POLICIES[0],0)[0])
            # Generate actual-time synthetic news, including a future perturbation and exact-cutoff event.
            nt=pd.date_range(days[0],days[-1]+pd.Timedelta(hours=16),freq='15min'); news=pd.DataFrame(dict(available=nt,finta_sentiment_score=rng.uniform(-1,1,len(nt))))
            ff,ss=features_both(sp,fu,news); cutoff=sp.Decision_Time.iloc[cut-1]
            pf,_=features_both(sp.iloc[:cut],fu.iloc[:cut],news.loc[news.available<cutoff]); np.testing.assert_allclose(ff.iloc[:cut].to_numpy(float),pf.to_numpy(float),rtol=1e-6,atol=1e-8,equal_nan=True)
            nn=news.copy(); nn.loc[nn.available>=cutoff,'finta_sentiment_score']*= -1
            np.testing.assert_allclose(sentiment_frame(news,[cutoff]),sentiment_frame(nn,[cutoff]),equal_nan=True)
            t=pd.Timestamp('2025-01-02 10:00'); edge=pd.DataFrame({'available':[t-pd.Timedelta(minutes=5),t],'finta_sentiment_score':[.4,-1.]})
            assert np.isclose(sentiment_frame(edge,[t]).SENT_DIR_1H.iloc[0],.4)
            # Availability uses actual crawl/score time, not publication, in strict modes.
            rp=Path(td)/'live.csv'; pd.DataFrame(dict(article_id=['x'],published_at=[str(t-pd.Timedelta(hours=2))],scraped_at=[str(t-pd.Timedelta(minutes=1))],finta_scored_at=[str(t+pd.Timedelta(minutes=1))],finta_sentiment_score=[.7],finta_revision=['a'*40],finta_precision=['fp32'])).to_csv(rp,index=False)
            cfg=dict(revision='a'*40,precision='fp32',delay_minutes=30); live,_=load_news(rp,cfg,'forward'); replay,_=load_news(rp,cfg,'replay')
            assert pd.isna(sentiment_frame(live,[t]).SENT_DIR_4H.iloc[0]) and np.isclose(sentiment_frame(replay,[t]).SENT_DIR_4H.iloc[0],.7)
            meta=metas['H05']; split=index_split(meta,bd); hd=Path(td)/'mini'; hd.mkdir(); profiles=ensure_profiles('H05',meta,split,ff,ss,hd); locks={}; frames={}; metrics={}
            for arm in ARMS:
                out=hd/arm; l=fit_select('H05',meta,ff,ss,split,out,days[90:110],grid=GRID[:1],families=('DLinear',),epochs=1,profiles=profiles[arm]); locks[arm]=l
                b=joblib.load(out/'winner_bundle.joblib'); rr,fc=evaluate_locked('H05',b,l,ff,meta.loc[meta.Decision_Time>=days[110]],days[110:],out,'outer'); assert rr['coverage']>.95; metrics[arm]=rr
                frames[arm]=pd.read_csv(out/'outer_predictions.csv',parse_dates=['Decision_Time','Target_Date']); assert (out/'all_model_trials.csv').exists() and (out/'all_policy_trials.csv').exists()
            assert profiles['price_sentiment']['compact'][:len(profiles['price_only']['compact'])]==profiles['price_only']['compact']
            assert any(c in DIR_NAMES for c in profiles['price_sentiment']['compact'])
            choice=choose_arm(locks); row,_=paired_result('H05','smoke',frames,days[110:]); assert row['n']>0 and choice in ARMS
            assert wfe_row('H05','smoke','a',200,20,100,10,1,1)['wfe_pct']==100
            assert not wfe_row('H05','smoke','a',0,20,100,10,0,1)['wfe_defined']
            assert wfe_row('H05','smoke','a',200,20,-100,10,1,1)['wfe_pct']==-100
            # Real package and CLI-facing inference, with a frozen selected checkpoint and no outcome fields.
            run=Path(td)/'deployrun'; run.mkdir(); shutil.copy2(__file__,run/'vn30_v15_engine.py'); reg=dict(engine_sha256=engine_digest(),environment=environment(),bar_convention='bar_start',news_config=cfg); save_json(reg,run/'registration.json'); (run/'environment.txt').write_text('\n'.join(f'{k}=={v}' for k,v in environment().items()))
            selected={}
            for h in HORIZONS:
                target=run/'final'/h; target.mkdir(parents=True); a=target/'price_only'; shutil.copytree(hd/'price_only',a); selected[h]='price_only'; save_json(dict(selected_arm='price_only'),target/'selected_arm.json')
            digest=write_deployment(run,reg,selected)
            decision=days[110]+pd.Timedelta(hours=10); sp0=sp.loc[sp.Bar_Start<decision].copy(); fu0=fu.loc[fu.Bar_Start<decision].copy(); fu0['Contract']='VN30F2506'; sp0['timestamp']=sp0.Bar_Start; fu0['timestamp']=fu0.Bar_Start
            ps=Path(td)/'spot.csv'; pq=Path(td)/'fut.csv'; sp0[['timestamp','Open','High','Low','Close','Volume']].to_csv(ps,index=False); fu0[['timestamp','Open','High','Low','Close','Volume','Contract']].to_csv(pq,index=False)
            result=infer_latest(run/'deployment',digest,'H05',ps,pq,decision); assert result['mode']=='PAPER_ONLY' and result['raw_scheduled_signal'] in ('BUY','HOLD','SELL')
        print('SYNTHETIC PASS: 8 families, 3 horizons, causal prefix/perturbation, purged splits, RF, training/ranking/calibration/tune/lock, prediction-before-label join, paired sentiment causality/RF/training, WFE, frozen deployment inference, HOLD and signal invariance.')
    finally: DEVICE,RF_TREES,BOOT_REPS,DEV_BEGIN=old



# ===== V15: immutable full-history FiNTA preparation =====
# Original article master stays untouched; only derived output is written.
PINNED_REVISION = '719fab0ddb06be6bd915837ca0b699a98c91f437'
PINNED_PRECISION = 'fp32'
PREP_PROTOCOL = 'V15_full_master_finta_v1'
SCORE_FIELDS = ['finta_p_bullish','finta_p_bearish','finta_p_uncertainty']
SCORE_BATCH = 16
SCORE_CHUNK = 256


def shared_price_range(paths, convention):
    """Only the two explicitly identified development snapshots may be read."""
    if len(paths)!=2 or list(hashes(paths).values())!=KNOWN_PRICE_SHA256:
        raise RuntimeError('Wrong OHLCV snapshots. Select the original two development CSVs, not updated files.')
    sp,fu=read_prices(paths,None,DEV_END,convention)
    common=pd.DatetimeIndex(sp.Bar_Start).intersection(pd.DatetimeIndex(fu.Bar_Start)).sort_values()
    if len(common)==0: raise RuntimeError('No shared valid timestamp between price files')
    begin=common[0]
    if begin>=pd.Timestamp(OUTER_BOUNDS['outer_1'][0]): raise RuntimeError('No common Train history before first outer fold')
    return dict(spot_first=str(sp.Bar_Start.min()),spot_last=str(sp.Bar_Start.max()),futures_first=str(fu.Bar_Start.min()),futures_last=str(fu.Bar_Start.max()),first_common_bar=str(begin),last_common_bar=str(common[-1]),common_bars=len(common),bar_convention=convention)


def text_norm(x):
    import html,unicodedata
    if x is None or pd.isna(x): return ''
    t=unicodedata.normalize('NFC',html.unescape(str(x)))
    t=re.sub(r'[\u200b-\u200f\u2060\ufeff\u00ad]','',t)
    return re.sub(r'\s+',' ',t.replace('\xa0',' ')).strip()


def post_tokens(s):
    s=re.sub(r'VN\s*-\s*Index','VN-Index',s,flags=re.I)
    s=re.sub(r'(\d+(?:[.,]\d+)?)\s+%',r'\1%',s)
    s=re.sub(r'\(\s+([^)]+)\s+\)',r'(\1)',s)
    return re.sub(r'\s*([/-])\s*',r'\1',text_norm(s))


def article_text(a):
    return [text_norm(t)+'. '+text_norm(c) for t,c in zip(a.title,a.clean_content)]


def text_digests(texts):
    return [hashlib.sha256(t.encode('utf-8')).hexdigest() for t in texts]


def scorer_versions():
    return {k:md.version(k) for k in ('transformers','pyvi','torch','pandas','numpy')}


class PinnedScorer:
    def __init__(self,cfg):
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        from pyvi import ViTokenizer
        if (cfg['revision'],cfg['precision'],cfg['recipe'],cfg['model'])!=(PINNED_REVISION,PINNED_PRECISION,FINTA_RECIPE,FINTA_MODEL):
            raise RuntimeError('Unexpected scorer configuration')
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok=AutoTokenizer.from_pretrained(FINTA_MODEL,revision=PINNED_REVISION,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(FINTA_MODEL,revision=PINNED_REVISION,trust_remote_code=False).float().to(self.device).eval()
        self.tokenize=ViTokenizer.tokenize
        labels=[str(self.model.config.id2label.get(i,'')).lower() for i in range(3)]
        # The fixed revision's ID order (Bullish/Bearish/Uncertainty) is recorded in CafeF V4.2.
        if self.model.config.num_labels!=3 or labels not in (['bullish','bearish','uncertainty'],['label_0','label_1','label_2']): raise RuntimeError(f'Scorer labels changed: {labels}')
        # FP32 arithmetic; no autocast/TF32.
        if self.device.type=='cuda':
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        print('FiNTA:',FINTA_MODEL,PINNED_REVISION,'fp32',self.device,flush=True)
    def score(self,texts):
        tokens=[post_tokens(self.tokenize(t)) for t in texts]
        enc=self.tok(tokens,padding=True,truncation=True,max_length=256,return_tensors='pt')
        enc={k:v.to(self.device) for k,v in enc.items()}
        with torch.inference_mode():
            p=torch.softmax(self.model(**enc).logits.float(),dim=-1).cpu().numpy()
        validate_probs(p)
        return p


def validate_probs(p):
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError('Invalid FiNTA probabilities')
    return p


def full_master_input(source):
    a=pd.read_csv(source,encoding='utf-8-sig',low_memory=False)
    need={'title','clean_content','published_at','master_article_key'}
    if not need<=set(a): raise ValueError(f'Master missing columns: {need-set(a)}')
    a['published_at']=parse_series(a.published_at)
    if a.published_at.isna().any() or (a.published_at>=DEV_END).any(): raise ValueError('Invalid or post-development publications in source master')
    a['master_article_key']=a.master_article_key.fillna('').astype(str).str.strip()
    if a.master_article_key.eq('').any() or not a.master_article_key.is_unique: raise ValueError('Master article keys missing or duplicated; audit original source')
    texts=article_text(a)
    if any(t=='. ' for t in texts): raise ValueError('Empty title AND body; repair source, never generate a fake score')
    return a,texts,text_digests(texts)


def verified_prior(prior, source_sha, a, digests, cfg):
    """Reuse earlier output only when its audit, original source, keys, dates, text and probabilities agree.
    No imputed revision and no editing of historical scoring time. Older audit may lack package versions;
    strict mode will instead rescore all rows. This function does not read model performance.
    """
    if not prior or not Path(prior).is_file(): return None,'No prior scored subset'
    p=Path(prior); ap=p.with_suffix('.audit.json')
    if not ap.is_file(): return None,'No prior scoring audit'
    try:
        au=read_json(ap)
        if au['source_sha256']!=source_sha or au['output_sha256']!=sha(p): raise ValueError('source/output hash mismatch')
        if (au['model'],au['revision'],au['precision'],au['recipe'])!=(cfg['model'],cfg['revision'],cfg['precision'],cfg['recipe']): raise ValueError('scorer mismatch')
        if au.get('historical_replay_only') is not True: raise ValueError('prior mode not documented')
        b=pd.read_csv(p,encoding='utf-8-sig',low_memory=False)
        b['master_article_key']=b.master_article_key.fillna('').astype(str).str.strip()
        if len(b)!=au['rows'] or not b.master_article_key.is_unique: raise ValueError('row count/key mismatch')
        pos=pd.Series(np.arange(len(a)),index=a.master_article_key)
        loc=pos.reindex(b.master_article_key).to_numpy()
        if pd.isna(loc).any(): raise ValueError('unknown old article keys')
        loc=loc.astype(int)
        if text_digests(article_text(b))!=[digests[i] for i in loc]: raise ValueError('article text changed')
        if not np.array_equal(parse_series(b.published_at).to_numpy(),a.published_at.iloc[loc].to_numpy()): raise ValueError('publication changed')
        if not b.finta_revision.eq(cfg['revision']).all() or not b.finta_precision.eq(cfg['precision']).all() or not b.finta_recipe.eq(cfg['recipe']).all(): raise ValueError('row scorer mismatch')
        pp=validate_probs(b[SCORE_FIELDS].to_numpy(float))
        if not np.allclose(pp[:,0]-pp[:,1],pd.to_numeric(b.finta_sentiment_score),atol=1e-6): raise ValueError('signed score mismatch')
        tt=parse_series(b.finta_scored_at)
        if tt.isna().any() or (tt<parse_series(b.published_at)).any() or (tt>local_now()).any(): raise ValueError('invalid actual scoring time')
        if 'scraped_at' in b:
            sc=parse_series(b.scraped_at); orig=parse_series(a.scraped_at.iloc[loc].reset_index(drop=True)) if 'scraped_at' in a else pd.Series(pd.NaT,index=b.index)
            if not (sc.eq(orig)|(sc.isna()&orig.isna())).all(): raise ValueError('crawl timestamp changed')
            if ((sc.notna())&(tt<sc)).any(): raise ValueError('scoring predates crawl')
        z=pd.DataFrame(pp,columns=SCORE_FIELDS); z['row_id']=loc; z['scored_text_sha256']=[digests[i] for i in loc]; z['finta_scored_at']=tt; z['finta_scoring_source']='audited_prior_rescore'
        return z,dict(prior_path=str(p.resolve()),prior_sha256=sha(p),prior_audit_sha256=sha(ap),prior_versions=au.get('versions'),rows=len(z))
    except (ValueError,KeyError,TypeError,AssertionError) as e:
        return None,'Prior not reusable: '+str(e)


def prepared_receipt(source,output,dev_paths,convention,receipt):
    z=read_json(receipt)
    if z['protocol']!=PREP_PROTOCOL or z['source_sha256']!=NEWS_HASH or sha(source)!=z['source_sha256'] or sha(output)!=z['output_sha256']:
        raise RuntimeError('Prepared snapshot/source hash mismatch. Do not replace expected hash with observed hash.')
    if z['output_path']!=str(Path(output).resolve()) or z['source_path']!=str(Path(source).resolve()): raise RuntimeError('Preparation paths differ')
    if z['price_sha256']!=hashes(dev_paths) or z['price_range']['bar_convention']!=convention: raise RuntimeError('Price snapshot or bar convention changed')
    if (z['revision'],z['precision'],z['recipe'],z['model'])!=(PINNED_REVISION,PINNED_PRECISION,FINTA_RECIPE,FINTA_MODEL): raise RuntimeError('Prepared scorer changed')
    return z


def prepare_full_master(source,output,dev_paths,convention,prior='',reuse_prior=True,scorer_factory=None):
    """Full master, all original rows. Resume exact scoring chunks only, never train/test here.
    scorer_factory is injectable ONLY for the synthetic unit test; notebook never sets it.
    """
    source=Path(source).resolve(); output=Path(output).resolve(); ap=output.with_suffix('.audit.json')
    if source==output: raise ValueError('Never overwrite original master')
    source_sha=sha(source)
    if source_sha!=NEWS_HASH: raise RuntimeError('Original CafeF master SHA256 differs; verify original snapshot')
    if ap.exists():
        if not output.exists(): raise RuntimeError('Audit exists but master missing')
        au=prepared_receipt(source,output,dev_paths,convention,ap)
        if au.get('reuse_prior_requested')!=bool(reuse_prior): raise RuntimeError('Reuse option changed. Use a NEW UNIFIED_NEWS path if another preparation is explicitly required before REGISTER.')
        print('PREPARED (verified, no rescore):',output); print('TRAIN COVERAGE:',au['train_prefix_article_counts']); return au
    pr=shared_price_range(dev_paths,convention); begin=pd.Timestamp(pr['first_common_bar'])
    print('PRICE COMMON RANGE:',pr,flush=True)
    a,texts,digests=full_master_input(source)
    cfg=dict(model=FINTA_MODEL,revision=PINNED_REVISION,precision=PINNED_PRECISION,recipe=FINTA_RECIPE,delay_minutes=NEWS_DELAY_MIN,dev_mode='replay')
    versions=scorer_versions() if scorer_factory is None else {'synthetic':'1'}
    old,prior_info=verified_prior(prior,source_sha,a,digests,cfg) if reuse_prior else (None,'Prior reuse disabled')
    make= PinnedScorer if scorer_factory is None else scorer_factory
    scorer=None
    # Compare a deterministic sample before reusing prior scores. Audit did not record library versions in V14.
    if old is not None and len(old):
        scorer=make(cfg); ids=np.unique(np.linspace(0,len(old)-1,min(8,len(old)),dtype=int)); sample=old.iloc[ids]
        pp=scorer.score([texts[int(i)] for i in sample.row_id])
        delta=float(np.max(np.abs(pp-sample[SCORE_FIELDS].to_numpy(float))))
        if delta>1e-4:
            old=None; prior_info={'reason':'Prior sample did not reproduce at tolerance 1e-4; rescore all','max_abs_probability_delta':delta}
        else: prior_info['sample_max_abs_probability_delta']=delta; prior_info['sample_n']=len(ids)
    used=set(old.row_id.astype(int)) if old is not None else set()
    pending=np.array([i for i in range(len(a)) if i not in used],dtype=int)
    # Every shard belongs to exactly one plan, including source, previous subset and versions.
    plan=dict(protocol=PREP_PROTOCOL,source_sha256=source_sha,rows=len(a),cfg=cfg,versions=versions,prior=prior_info,reused_rows=len(used),pending_sha256=hashlib.sha256(pending.astype('<i8').tobytes()).hexdigest(),chunk_size=SCORE_CHUNK,batch_size=SCORE_BATCH)
    # Numerical re-check may vary by hardware; identity uses stable provenance, not tiny sample difference.
    keyplan=copy.deepcopy(plan)
    if isinstance(keyplan['prior'],dict): keyplan['prior'].pop('sample_max_abs_probability_delta',None)
    plan_id=normalized_hash(keyplan); shards=output.parent/'.v15_score_cache'/plan_id; shards.mkdir(parents=True,exist_ok=True)
    plan_path=shards/'plan.json'
    if plan_path.exists():
        if read_json(plan_path)!=jsonable(keyplan): raise RuntimeError('Scoring resume plan differs')
    else: exclusive_json(plan_path,keyplan)
    pieces=[old] if old is not None else []
    print('MASTER ROWS:',len(a),'REUSE:',len(used),'TO SCORE:',len(pending),'CACHE:',shards,flush=True)
    for k,start in enumerate(range(0,len(pending),SCORE_CHUNK)):
        ids=pending[start:start+SCORE_CHUNK]; fp=shards/f'{k:05d}.csv'; hp=fp.with_suffix('.json')
        if hp.exists():
            if not fp.is_file() or read_json(hp)['sha256']!=sha(fp): raise RuntimeError('Scoring cache damaged: '+str(fp))
            z=pd.read_csv(fp); print(f'Chunk {k+1}: reuse verified shard',flush=True)
        else:
            if scorer is None: scorer=make(cfg)
            rr=[]
            for j in range(0,len(ids),SCORE_BATCH):
                ix=ids[j:j+SCORE_BATCH]; pp=scorer.score([texts[i] for i in ix]); now=local_now()
                r=pd.DataFrame(pp,columns=SCORE_FIELDS); r['row_id']=ix; r['scored_text_sha256']=[digests[i] for i in ix]; r['finta_scored_at']=now; r['finta_scoring_source']='new_rescore'; rr.append(r)
            z=pd.concat(rr,ignore_index=True); write_csv(z,fp); exclusive_json(hp,dict(sha256=sha(fp),rows=len(z))); print(f'Chunk {k+1}/{math.ceil(len(pending)/SCORE_CHUNK)} saved',flush=True)
        if not np.array_equal(z.row_id.to_numpy(),ids) or z.scored_text_sha256.tolist()!=[digests[i] for i in ids]: raise RuntimeError('Scoring shard identity mismatch')
        validate_probs(z[SCORE_FIELDS].to_numpy(float)); z['finta_scored_at']=parse_series(z.finta_scored_at)
        if z.finta_scored_at.isna().any(): raise RuntimeError('Missing actual score time')
        pieces.append(z)
    if scorer is not None: del scorer; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    z=pd.concat(pieces,ignore_index=True).sort_values('row_id').reset_index(drop=True)
    if not np.array_equal(z.row_id.to_numpy(),np.arange(len(a))) or z.scored_text_sha256.tolist()!=digests: raise RuntimeError('Concatenation omitted or duplicated articles')
    pp=validate_probs(z[SCORE_FIELDS].to_numpy(float))
    # Original data content, source keys, classification and original crawl time remain in original master.
    # Overwrite ONLY score-derived columns, including label/confidence (old V14 subset left these stale).
    for c in SCORE_FIELDS+['scored_text_sha256','finta_scored_at','finta_scoring_source']: a[c]=z[c].to_numpy()
    a['finta_sentiment_score']=pp[:,0]-pp[:,1]; a['finta_sentiment_label']=np.array(['Bullish','Bearish','Uncertainty'])[pp.argmax(1)]; a['finta_sentiment_confidence']=pp.max(1)
    a['finta_revision']=PINNED_REVISION; a['finta_precision']=PINNED_PRECISION; a['finta_recipe']=FINTA_RECIPE
    pub=a.published_at; crawl=parse_series(a.scraped_at) if 'scraped_at' in a else pd.Series(pd.NaT,index=a.index); scored=parse_series(a.finta_scored_at)
    proxy=parse_series(a.available_at_model_compatible) if 'available_at_model_compatible' in a else pd.Series(pd.NaT,index=a.index)
    proven=crawl.notna()&scored.notna()&(crawl>=pub)&(scored>=crawl)
    old_live=parse_series(a.available_at_live_safe) if 'available_at_live_safe' in a else pd.Series(pd.NaT,index=a.index)
    a['available_at_live_safe']=pd.concat([pub+pd.Timedelta(minutes=NEWS_DELAY_MIN),proxy,crawl,scored,old_live],axis=1).max(axis=1).where(proven)
    a['v15_historical_replay_only']=True
    if sha(source)!=source_sha: raise RuntimeError('Original source changed during preparation')
    output.parent.mkdir(parents=True,exist_ok=True); tmp=output.with_suffix('.building.csv'); write_csv(a,tmp)
    # Validate the same parser used by REGISTER, before publishing immutable file.
    valid,na=load_news(tmp,cfg,'replay',end=DEV_END)
    counts={k:int(((valid.available>=begin)&(valid.available<pd.Timestamp(v[0]))).sum()) for k,v in list(OUTER_BOUNDS.items())+[('final',FINAL_BOUNDS)]}
    print('TRAIN COVERAGE:',counts,'PASS:',min(counts.values())>=30)
    if min(counts.values())<30: raise RuntimeError('Insufficient usable news; inspect metadata/coverage, not outcomes')
    digest=sha(tmp)
    if output.exists():
        if sha(output)!=digest: raise RuntimeError('Existing unaudited master differs; preserve it and use a new output path')
        tmp.unlink()
    else: os.replace(tmp,output)
    au=dict(protocol=PREP_PROTOCOL,created_utc=utc_now(),source_path=str(source),source_sha256=source_sha,output_path=str(output),output_sha256=digest,price_sha256=hashes(dev_paths),price_range=pr,rows=len(a),reuse_prior_requested=bool(reuse_prior),rows_reused=len(used),rows_rescored=len(pending),prior=prior_info,versions=versions,model=FINTA_MODEL,revision=PINNED_REVISION,precision=PINNED_PRECISION,recipe=FINTA_RECIPE,historical_replay_only=True,train_prefix_article_counts=counts,news_audit=na,year_counts={str(k):int(v) for k,v in pub.dt.year.value_counts().sort_index().items()},note='Full source master preserved by row identity. Historical scoring reconstructed after publication; actual timestamps retained. Prior subset, if reused, has matching source/output hashes, recipe, text and sample scores; earlier package versions may be unknown.')
    exclusive_json(ap,au); print('PREPARED:',output,'\nOUTPUT SHA256:',digest,'\nAUDIT:',ap); return au


def preflight_train_coverage(dev_paths, convention, news, begin):
    """Before REGISTER only: verify split counts and signed sentiment coverage (no forecast/PnL)."""
    import tempfile
    global ROOT_OUT, DEV_BEGIN
    had_root='ROOT_OUT' in globals(); old_root=globals().get('ROOT_OUT'); old_begin=DEV_BEGIN
    try:
        DEV_BEGIN=pd.Timestamp(begin); sp,fu=read_prices(dev_paths,None,DEV_END,convention)
        with tempfile.TemporaryDirectory() as td:
            ROOT_OUT=Path(td); metas=build_all_samples(sp,fu,LOOKBACK)
            # Only causal features and Train metadata are inspected; never evaluate returns or policies here.
            pf,_=price_features(sp,fu); sf=sentiment_frame(news,sp.Decision_Time)
            rows=[]
            for fold,dates in list(OUTER_BOUNDS.items())+[('final',FINAL_BOUNDS)]:
                bounds=bounds_for(dates)
                for h,m in metas.items():
                    ix=index_split(m,bounds); anchor=m.Anchor_Index.iloc[ix['Train']].to_numpy(int)
                    x=sf.iloc[anchor]; px=pf.iloc[anchor]
                    signed=[c for c in DIR_NAMES if x[c].notna().mean()>=.25 and x[c].nunique()>1]
                    nprice=sum(px[c].notna().mean()>=.25 and px[c].nunique()>1 for c in px.columns)
                    if not signed or nprice<8: raise RuntimeError(f'{fold}/{h}: RF coverage preflight failed (signed={signed}, price={nprice}); inspect source rather than bypass coverage')
                    rows.append(dict(fold=fold,horizon=h,**{k:int(len(v)) for k,v in ix.items()},first_train_decision=str(m.Decision_Time.iloc[ix['Train']].min()),last_train_target=str(m.Target_Date.iloc[ix['Train']].max()),signed_sentiment_eligible=signed,signed_coverage={c:float(x[c].notna().mean()) for c in DIR_NAMES},price_features_eligible=int(nprice)))
            print('Preflight complete: split/sample and RF input coverage, no model or PnL evaluated.'); display(pd.DataFrame(rows)); return rows
    finally:
        DEV_BEGIN=old_begin
        if had_root: ROOT_OUT=old_root
        else: globals().pop('ROOT_OUT',None)
