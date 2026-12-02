"""Reproduce the tables and figures in Dozhdikov's manuscript from frozen data."""
from pathlib import Path
import json
import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
TABLES, FIGURES = ROOT / 'tables', ROOT / 'figures'
for directory in (TABLES, FIGURES):
    directory.mkdir(exist_ok=True)
db = duckdb.connect()
for table in ('fact_education_panel', 'fact_education_od', 'fact_international'):
    db.read_parquet(str(ROOT / 'data' / f'{table}.parquet')).create_view(table)

def table(sql):
    return db.sql(sql).df()

def ratio(a, b):
    return 100 * a / b

edu = table("""select year, territory_code, territory_name, territory_level, funding, measure, value
from fact_education_panel where sector='VO' and education_level='all'
and education_form='all' and measure in ('admission','admission_other_region','admission_prev_abroad')""")
vo = edu.pivot(index=['year','territory_code','territory_name','territory_level'],
               columns=['measure','funding'], values='value')
vo.columns = ['_'.join(c) for c in vo.columns]
vo = vo.reset_index()
cols = ['admission_all','admission_budget','admission_fee','admission_other_region_all',
        'admission_other_region_budget','admission_prev_abroad_all']
for col in cols:
    vo[col] = vo[col].astype('Int64')
assert (vo.admission_all == vo.admission_budget + vo.admission_fee).all()
vo['other_fee'] = vo.admission_other_region_all - vo.admission_other_region_budget
vo['other_pct'] = ratio(vo.admission_other_region_all, vo.admission_all).astype(float)
vo['other_budget_pct'] = ratio(vo.admission_other_region_budget, vo.admission_budget).astype(float)
vo['other_fee_pct'] = ratio(vo.other_fee, vo.admission_fee).astype(float)
vo['fee_share_among_other'] = ratio(vo.other_fee, vo.admission_other_region_all).astype(float)
vo['fee_share_total'] = ratio(vo.admission_fee, vo.admission_all).astype(float)
vo['abroad_pct'] = ratio(vo.admission_prev_abroad_all, vo.admission_all).astype(float)
national = vo[vo.territory_level.eq('country')].set_index('year').sort_index()
regional = vo[vo.territory_level.eq('region') & vo.year.ge(2021)].copy()
capitals = ['45000000','40000000']
stable = regional.dropna(subset=['other_pct']).groupby('territory_code').year.nunique()
stable = set(stable[stable.eq(5)].index)
regional = regional[regional.territory_code.isin(stable)].sort_values(['year','territory_code'])
assert len(stable) == 83 and list(national.loc[2021:2025].index) == list(range(2021,2026))
capital = regional[regional.territory_code.isin(capitals)]
others = regional[~regional.territory_code.isin(capitals)]
ranks = others.groupby('year').other_pct.agg(q1=lambda x:x.quantile(.25),
          median='median',q3=lambda x:x.quantile(.75)).reset_index()
ranks['n'] = others.groupby('year').size().values
capital_shares = capital.groupby('year').admission_other_region_all.sum()
ranks['cap_share_federal'] = ranks.year.map(ratio(capital_shares,national.admission_other_region_all))
ranks['cap_share_covered'] = ranks.year.map(ratio(capital_shares,regional.groupby('year').admission_other_region_all.sum()))
snap = national.loc[2021:2025].copy()
assert int(snap.loc[2025,'admission_other_region_all']) == 432091
assert int(snap.loc[2025,'other_fee'] - snap.loc[2021,'other_fee']) == 110975

# Symmetric two-group decomposition of the national change in percentage points.
start, end = snap.loc[2021], snap.loc[2025]
d = []
for place in ('budget','fee'):
    weight0 = start[f'admission_{place}']/start.admission_all
    weight1 = end[f'admission_{place}']/end.admission_all
    rate0, rate1 = start[f'other_{place}_pct'], end[f'other_{place}_pct']
    d.append((place,weight0,weight1,rate0,rate1,(weight1+weight0)/2*(rate1-rate0),
              (rate1+rate0)/2*(weight1-weight0)))
decomp = pd.DataFrame(d,columns=['funding','weight_2021','weight_2025','rate_2021','rate_2025','within_pp','composition_pp'])
assert abs(decomp[['within_pp','composition_pp']].sum().sum() - (end.other_pct-start.other_pct)) < 1e-10

intl = table("""select * from fact_international
where measure in ('inbound_degree_stock','inbound_total','outbound_degree_stock','outbound_total')
order by year, measure, origin_code, destination_code""")
totals = intl[intl.measure.isin(['inbound_total','outbound_total'])].pivot(index='year',columns='measure',values='value').reindex(range(2015,2026))
totals.index.name = 'year'
coverage = intl[intl.measure.str.contains('degree_stock')].groupby(['measure','year']).value.agg(codes='count',disclosed_total='sum',positive_codes=lambda x:(x>0).sum()).reset_index()

def mix(measure, code, name, y0, y1):
    a = intl[intl.measure.eq(measure)]
    part = a.pivot(index=code,columns='year',values='value')[[y0,y1]].dropna()
    names = a.drop_duplicates(code).set_index(code)[name]
    n = len(part)
    v0,v1 = part[y0].sum(),part[y1].sum()
    s0,s1 = part[y0]/v0,part[y1]/v1
    result = pd.DataFrame({'code':part.index,'name':names.reindex(part.index).values,
        'start_year':y0,'end_year':y1,'start_value':part[y0].values,'end_value':part[y1].values,
        'start_pct':100*s0.values,'end_pct':100*s1.values,'delta_pp':100*(s1-s0).values})
    o = {'measure':measure,'start':y0,'end':y1,'n':n,'start_total':float(v0),'end_total':float(v1),
         'coverage_start':float(100*v0/a.loc[a.year.eq(y0),'value'].sum()),
         'coverage_end':float(100*v1/a.loc[a.year.eq(y1),'value'].sum()),
         'variation_pp':float(50*abs(s1-s0).sum()),'hhi_start':float((s0*s0).sum()),
         'hhi_end':float((s1*s1).sum())}
    return result.sort_values(['delta_pp','code'],ascending=[False,True]), o
inflow, in_stats = mix('inbound_degree_stock','origin_code','origin_name',2020,2025)
in_alt, in_altstat = mix('inbound_degree_stock','origin_code','origin_name',2019,2025)
outflow,out_stats = mix('outbound_degree_stock','destination_code','destination_name',2022,2024)
out_alt,out_altstat = mix('outbound_degree_stock','destination_code','destination_name',2022,2025)
intl_qf = intl[intl.measure.isin(['inbound_total','outbound_total'])][['measure','year','value','qualifier']]

spo = table("""select * from fact_education_od where year between 2022 and 2024
and direction in ('interregional','local') order by year,origin_code,destination_code""")
assert not spo.duplicated(['year','origin_code','destination_code']).any()
all_pairs=spo[spo.direction.eq('interregional')]
wide = all_pairs.pivot(index=['origin_code','destination_code'],columns='year',values='value').dropna()
local = spo[spo.direction.eq('local')].pivot(index='origin_code',columns='year',values='value').dropna()
spo_t = pd.DataFrame({'interregional_full':all_pairs.groupby('year').value.sum(),
                      'interregional_comparable':wide.sum(),'within_comparable':local.sum(),
                      'pairs_full':all_pairs.groupby('year').size()})
spo_t['share_comparable_pct'] = ratio(spo_t.interregional_comparable,spo_t.interregional_comparable+spo_t.within_comparable)
spo_t['cap_share_full_pct'] = ratio(all_pairs[all_pairs.destination_code.isin(capitals)].groupby('year').value.sum(), spo_t.interregional_full)
spo_t.index.name='year'
assert len(wide) == 7140 and len(local) == 85
assert int(spo_t.loc[2024,'interregional_comparable']) == 100017
named_routes = all_pairs[all_pairs.year.eq(2024)].sort_values(['value','origin_code','destination_code'],ascending=[False,True,True])
noncap_pairs = wide.loc[~wide.index.get_level_values(0).isin(capitals) & ~wide.index.get_level_values(1).isin(capitals)]
noncap_balance = noncap_pairs.groupby(level=1).sum().sub(noncap_pairs.groupby(level=0).sum(),fill_value=0)
persistent = noncap_balance[(noncap_balance > 0).all(axis=1)]
assert len(persistent) == 34

output = {
    'VO_Russia': snap.reset_index(), 'VO_regions_83':regional,
    'VO_capitals':capital, 'VO_regions_summary':ranks, 'VO_decomposition':decomp,
    'UIS_totals':totals.reset_index(), 'UIS_totals_flags':intl_qf, 'UIS_coverage':coverage,
    'UIS_in_2020_2025':inflow, 'UIS_in_2019_2025':in_alt, 'UIS_out_2022_2024':outflow,
    'UIS_out_2022_2025':out_alt, 'UIS_structure':pd.DataFrame([in_stats,in_altstat,out_stats,out_altstat]),
    'SPO_campaigns':spo_t.reset_index(), 'SPO_pairs_2024':named_routes[['origin_name','destination_name','value']],
    'SPO_other_centers':persistent.rename_axis('region_code').reset_index().rename(columns=str)
}
for name, frame in output.items():
    frame.to_csv(TABLES/f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.10g')

with pd.ExcelWriter(TABLES/'Article_tables.xlsx', engine='openpyxl') as writer:
    for name, frame in output.items():
        frame.to_excel(writer, sheet_name=name,index=False)
        sheet=writer.sheets[name]
        sheet.freeze_panes='B2'
        sheet.auto_filter.ref=sheet.dimensions
        for cell in sheet[1]:
            cell.font=Font(name='Calibri',size=11,color='FFFFFF',bold=True)
            cell.fill=PatternFill('solid',fgColor='244C62')
        for col in sheet.columns:
            col_width=min(48,max(13,len(str(col[0].value))+2,max((len(str(cell.value))+2 for cell in col if isinstance(cell.value,str)),default=0)))
            sheet.column_dimensions[get_column_letter(col[0].column)].width=col_width
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value,float):
                    cell.number_format='#,##0.0000' if not cell.value.is_integer() else '#,##0'
                    cell.alignment=Alignment(horizontal='right')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False, 'axes.titlesize':11,'axes.grid':False,
                     'axes.labelcolor':'#26333a','xtick.color':'#36454b','ytick.color':'#36454b',
                     'svg.fonttype':'none'})
navy='#184e68'
teal='#38796d'
brick='#9b4f39'

def finish(fig, stem):
    fig.savefig(FIGURES/(stem+'.png'), dpi=300, bbox_inches='tight',facecolor='white')
    fig.savefig(FIGURES/(stem+'.svg'), bbox_inches='tight',facecolor='white')
    fig.savefig(FIGURES/(stem+'.jpg'), dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained')
ax.bar(snap.index,snap.admission_other_region_budget/1000,.56,label='Бюджет',color=navy)
ax.bar(snap.index,snap.other_fee/1000,.56,bottom=snap.admission_other_region_budget/1000,
       label='Договор',color=teal, hatch='//',edgecolor='#2a6258',linewidth=.28)
ax.set_xticks(snap.index)
ax.set_ylabel('Зачисленные, тыс. человек')
ax.set_ylim(0,485)
ax.legend(frameon=False,loc='upper left',ncols=2)
ax.grid(axis='y',color='#d9e3e7')
ax.set_axisbelow(True)
for y,row in snap.iterrows():
    for value,mid in [(row.admission_other_region_budget,row.admission_other_region_budget/2),
                      (row.other_fee,row.admission_other_region_budget+row.other_fee/2)]:
        ax.text(y,mid/1000,f'{value/1000:.1f}'.replace('.',','),color='white',ha='center',va='center',fontsize=9.7)
finish(fig,'Fig1_VO_funding')

fig,ax=plt.subplots(figsize=(7.1,3.7),layout='constrained')
ax.fill_between(ranks.year,ranks.q1,ranks.q3,color='#e0e9ed',label='Средние 50% остальных субъектов')
ax.plot(ranks.year,ranks['median'],color='#4b606a',lw=1.6,ls='--',label='Медиана 81 субъекта')
for code,color,mark in zip(capitals,[navy,brick],['o','s']):
    dat=capital[capital.territory_code.eq(code)]
    ax.plot(dat.year,dat.other_pct,color=color,marker=mark,lw=2, label=dat.territory_name.iloc[0])
ax.set_xticks(snap.index)
ax.set_ylim(0,58)
ax.set_ylabel('Доля принятых из другого субъекта, %')
ax.grid(axis='y',color='#d9e3e7')
ax.set_axisbelow(True)
ax.legend(frameon=False,ncols=2,loc='lower center',fontsize=8.5)
finish(fig,'Fig2_VO_regions')

fig,axes=plt.subplots(2,1,figsize=(7.2,4.7),sharex=True,layout='constrained')
for ax,series, label,color,letter in zip(axes,['inbound_total','outbound_total'],
        ['Международно мобильные студенты в России','Международно мобильные студенты из России за рубежом'],[navy,brick],['а','б']):
    ax.plot(totals.index,totals[series]/1000, marker='o' if letter=='а' else 's',lw=1.9,color=color)
    ax.set_title(f'{letter}) {label}',loc='left')
    ax.set_ylabel('тыс. человек')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',color='#d9e3e7');ax.set_axisbelow(True)
axes[-1].set_xticks(range(2015,2026))
axes[-1].tick_params(axis='x',labelsize=9.2)
finish(fig,'Fig3_UIS_totals')

label_ru={'CHN':'Китай','IND':'Индия','TKM':'Туркменистан','KAZ':'Казахстан',
          'UZB':'Узбекистан','UKR':'Украина','BLR':'Беларусь',
          'TUR':'Турция','CZE':'Чехия','DEU':'Германия','GBR':'Великобритания','FRA':'Франция'}
fig,axes=plt.subplots(1,2,figsize=(7.3,3.45),layout='constrained')
panels=[(inflow,['CHN','IND','TKM','KAZ','UKR','UZB'],'а) В России, 2020–2025'),
        (outflow,['TUR','CZE','DEU','GBR','FRA'],'б) За рубежом, 2022–2024')]
for ax,(dataset,keys,title) in zip(axes,panels):
    part=dataset.set_index('code').loc[keys].sort_values('delta_pp')
    ax.barh([label_ru[k] for k in part.index],part.delta_pp,color=[teal if v>0 else brick for v in part.delta_pp])
    ax.axvline(0,color='#344c56',lw=.8)
    ax.set_title(title,loc='left')
    ax.set_xlim(-6.0,6.1)
    ax.set_xlabel('Изменение доли, п. п.')
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis='x',color='#d9e3e7');ax.set_axisbelow(True)
finish(fig,'Fig4_UIS_shares')

print('Complete: 16 tables, 4 figures in three formats.')
