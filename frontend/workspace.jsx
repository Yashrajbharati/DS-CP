import React, {useEffect, useState} from 'react'
import {createRoot} from 'react-dom/client'
import './workspace.css'

const send = (type, data={}) => parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...data}, '*')
const navigate = (page, id=null) => send('setComponentValue',{dataType:'json',value:{page,id,nonce:crypto.randomUUID()}})
function Search({value,onChange,label}) {
  return <input className="search" type="search" aria-label={label} placeholder={label} value={value} onChange={e=>onChange(e.target.value)}/>
}
function Overview({pending, confirmed, filingCount}) {
  const [filter,setFilter]=useState(()=>pending.length && pending.every(row=>row.blocked)?'No slot available':'Ready to book')
  const [query,setQuery]=useState('')
  const groups={
    'Ready to book':pending.filter(row=>!row.blocked),
    'No slot available':pending.filter(row=>row.blocked),
    'Confirmed today':confirmed
  }
  const isConfirmed=filter==='Confirmed today'
  const rows=groups[filter].filter(row=>(row.ref+' '+row.type).toLowerCase().includes(query.trim().toLowerCase()))
  return <main className="operations">
    <section className="panel worklist docket"><div className="head"><h2>Work queue</h2>
      {groups[filter].length>0 && <Search label="Search filings" value={query} onChange={setQuery}/>}</div>
      <div className="queue-layout"><div className="queue-filters" role="group" aria-label="Filter work queue">{Object.entries(groups).map(([label,items])=>
        <button key={label} aria-pressed={filter===label} onClick={()=>{setFilter(label);setQuery('')}}
          className={label==='No slot available' && items.length?'attention':''}><span className="queue-indicator" aria-hidden="true"/><span>{label}</span> <b>{items.length}</b></button>)}</div>
      <div className="queue-results" aria-live="polite">{rows.length?<div className="scroll"><table><thead><tr>{['Filing reference','Case type','Next task',isConfirmed?'Confirmed slot':'Proposed slot','Action'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map(row=><tr key={row.id}><td><button className="link" onClick={()=>navigate('Cases',row.id)}>{row.ref}</button></td>
        <td>{row.type}</td><td>{row.task}</td><td>{row.blocked && <span className="warning-label">No slot available</span>}
        <span className={row.blocked?'slot-reason':isConfirmed?'':'proposal'}>{row.slot}</span></td>
        <td><button className="row-action" onClick={()=>row.blocked?navigate('Resources'):navigate('Cases',row.id)}>
          {row.blocked?row.capacity_action:isConfirmed?'View filing':'Review booking'}</button></td></tr>)}</tbody></table></div>
      :filingCount===0?<div className="queue-welcome"><div className="paper-stack" aria-hidden="true"><i/><i/><i/></div><strong>No filings yet</strong><p>Upload the first case PDF for this court.</p><button className="intake-action" onClick={()=>navigate('Cases')}>Register filing <span aria-hidden="true">→</span></button></div>:<p className="empty">{query?'No matching filing. Try another reference or case type.':isConfirmed?'No filings have a confirmed booking scheduled today.':filter==='No slot available'?'No pending filings are missing a slot.':'No filings have a suggested time ready to book.'}</p>}
      </div></div>
    </section>
  </main>
}
function RiskBar({label,value,historical=false}) {
  const percent=(100*value).toFixed(1)+'%'
  return <div className="risk"><div className="risk-line"><span>{label}</span><b>{percent}</b></div>
    <div className={'bar-track'+(historical?' historical':'')} aria-hidden="true"><i style={{width:percent}}/></div></div>
}
function DurationRange({result, cohort}) {
  const {lower_months:lower, median_months:median, upper_months:upper}=result
  if (![lower, median, upper].every(Number.isFinite)) return null
  const historical=cohort?.median
  const hasHistory=Number.isFinite(historical)
  const scale=Math.max(1, upper, median, hasHistory?historical:0)
  const position=value=>100*value/scale+'%'
  return <figure className="duration-range">
    <figcaption>Case duration in months</figcaption>
    <div className="range-axis" aria-hidden="true">
      <i className="range-band" style={{left:position(lower),width:position(upper-lower)}}/>
      <i className="range-estimate" style={{left:position(median)}}/>
      {hasHistory && <i className="range-history" style={{left:position(historical)}}/>}
    </div>
    <div className="time-axis" aria-hidden="true"><span>0</span><span>{scale}</span></div>
    <dl className="range-values">
      <div><dt>90% estimated range</dt><dd>{lower}–{upper} months</dd></div>
      <div><dt>Model median</dt><dd>{median} months</dd></div>
      {hasHistory && <div><dt>Historical median</dt><dd>{historical} months across {cohort.resolved.toLocaleString()} comparable cases</dd></div>}
    </dl>
  </figure>
}

const progressSteps=['Filed','Document check','Hearing','Closed']
const stepByStage={registered:1,scrutiny_scheduled:1,scrutinized:2,hearing_scheduled:2,heard:3,disposed:3}
function CaseProgress({stage}) {
  if (!(stage in stepByStage)) return null
  const current=stepByStage[stage]
  return <ol className="case-progress" aria-label="Case progress">{progressSteps.map((label,index)=>{
    const done=stage==='disposed' ? index===0 || index===3 : index<current
    const active=index===current && !done
    const status=done?'Complete':active?'Current step':stage==='disposed'?'':'Upcoming'
    return <li key={label} aria-current={active?'step':undefined} className={active?'active':done?'done':''}>
      <b>{label}</b>{status && <small>{status}</small>}</li>
  })}</ol>
}

function Forecast({result, cohort}) {
  return <section className="panel forecast">
    <div><h2>Estimated time to close the case</h2>
      <div className="estimate">{result.median_months ?? 'Unavailable'} {result.median_months!=null && <small>months</small>}</div>
      <p>The estimate counts from the filing date.</p>
      <DurationRange result={result} cohort={cohort}/>
    </div>
    <div><h2>Chance of taking more than two years</h2>
      <p>The model estimates a <b>{(100*result.delay_probability).toFixed(1)}% chance</b> that this case takes more than two years.</p>
      <RiskBar label="Model estimate for this filing" value={result.delay_probability}/>
      {cohort ? <><RiskBar label="Observed in similar cases" value={cohort.delayed/cohort.resolved} historical/>
        <p>{cohort.delayed.toLocaleString()} of {cohort.resolved.toLocaleString()} similar closed cases at this court took more than two years. Their median duration was {cohort.median} months.</p>
        <small>Historical filings, 2010–2018, across all dataset splits.</small></> :
        <p>No resolved historical comparison is available for this court and filing type.</p>}
    </div></section>
}

const minutes = value => Number(value.slice(0,2))*60 + Number(value.slice(3,5))
function Timeline({title, side, date, rows, lanes, resources, start, end, selected}) {
  return <section className="timeline"><h3>{title}</h3>
    {lanes.map(id => {
      const blocks = rows.filter(row=>row[side]?.date===date && row[side].resources.includes(id))
        .sort((a,b)=>a[side].start.localeCompare(b[side].start))
      return <div className="lane" key={id}><b>{resources[id]}</b>
        <div className="time-track" aria-hidden="true">{blocks.map(row=>{
          const slot=row[side]
          return <i key={row.case_id} className={row.case_id===selected?'selected-block':side==='after'&&row.gain>0?'advance':''}
            title={row.filing+' · '+slot.start+'–'+slot.end} style={{
              left:(minutes(slot.start)-minutes(start))/(minutes(end)-minutes(start))*100+'%',
              width:(minutes(slot.end)-minutes(slot.start))/(minutes(end)-minutes(start))*100+'%'
            }}/>
        })}</div><div className="time-axis"><span>{start}</span><span>{end}</span></div>
        {blocks.length ? blocks.map(row=><div key={row.case_id} className={'slot '+(side==='after'&&row.gain>0?'improved':'')+(row.case_id===selected?' selected-slot':'')}>
          <time>{row[side].start}–{row[side].end}</time><span>{row.filing}</span>
          {side==='after'&&row.gain>0 && <small>{row.gain} min earlier</small>}
        </div>) : <p>No proposed slot</p>}
      </div>
    })}</section>
}

function Scenario({scenario:s}) {
  const [chosen,setChosen]=useState('')
  const [selected,setSelected]=useState(null)
  const [timelineOpen,setTimelineOpen]=useState(false)
  const affected=row=>{
    if (!row.before || !row.after) return Boolean(row.before || row.after)
    return row.gain!==0 || row.before.resources.length!==row.after.resources.length ||
      row.before.resources.some(id=>!row.after.resources.includes(id))
  }
  const rows=s.rows
  const filing=rows.find(row=>row.case_id===selected)
  const resourceLabels={staff:'Registry clerks',courtroom:'Courtrooms',session:'Hearing sessions'}
  const changes=Object.entries(s.target).filter(([kind,count])=>s.original[kind]!==count)
  function selectFiling(row) {
    setSelected(row.case_id)
    setChosen(row.after?.date ?? row.before?.date ?? '')
    setTimelineOpen(true)
  }
  const dates=[...new Set(s.rows.flatMap(row=>[row.before?.date,row.after?.date]).filter(Boolean))].sort()
  const date=dates.includes(chosen)?chosen:dates[0]
  const lanes=[...new Set(s.rows.flatMap(row=>[row.before,row.after].filter(slot=>slot?.date===date && slot).flatMap(slot=>slot.resources)))]
  const slots=s.rows.flatMap(row=>[row.before,row.after]).filter(slot=>slot && slot.date===date)
  const start=slots.map(slot=>slot.start).sort()[0]
  const end=slots.map(slot=>slot.end).sort().at(-1)
  const newly=s.rows.filter(r=>!r.before&&r.after).length
  const lost=s.rows.filter(r=>r.before&&!r.after).length
  const waiting=s.rows.filter(r=>!r.after).length
  const onlyScrutiny=s.rows.length>0 && s.rows.every(r=>r.task_type==='scrutiny')
  const later=s.rows.filter(row=>row.gain<0).length
  const task=onlyScrutiny?'document check':'next task'
  const countText=n=>n+' filing'+(n===1?'':'s')
  const outcomes=[]
  if (lost) outcomes.push(countText(lost)+(lost===1?' loses':' lose')+' a slot')
  if (newly) outcomes.push(countText(newly)+(newly===1?' gets':' get')+' a slot')
  if (later) outcomes.push(countText(later)+' would wait longer')
  if (s.earlier) outcomes.push(countText(s.earlier)+' could start earlier')
  let heading=outcomes.join(' · ')
  if (rows.length && later===rows.length) heading=(later>1?'All ':'')+countText(later)+' would wait longer for '+(later===1?'its ':'their ')+task
  if (!heading) heading=waiting===rows.length?'No slots are available':'Suggested start times stay the same'
  if (!rows.length) heading='No filings are waiting for a slot. You can still save these resource counts.'
  if (!changes.length) return <section className="panel scenario"><p>Change a resource count to preview its effect.</p></section>
  const maxChange=Math.max(1,...rows.map(row=>Math.abs(row.gain||0)))
  const displayDay=iso=>new Intl.DateTimeFormat('en-GB',{day:'numeric',month:'short',year:'numeric'}).format(new Date(iso+'T12:00:00'))
  const formatSlot=(slot,reason)=>slot
    ? <>{slot.start}{dates.length>1 && <small>{displayDay(slot.date)}</small>}</>
    : <>No slot<small>{reason.replace(/staff/g,'registry clerk').replace(/\bsession\b/g,'hearing session')}</small></>
  return <section className="panel scenario">
    {changes.length>0 && <ul className="capacity-changes">{changes.map(([kind,count])=>
      <li key={kind}>{resourceLabels[kind]} <b>{s.original[kind]} → {count}</b></li>)}</ul>}
    <h2>{heading}</h2>
    {dates.length===1 && <p>Start times for {displayDay(dates[0])}</p>}
    {rows.length>0 && <div className="scroll"><table><thead><tr>{['Filing','Current start','Proposed start','Change in wait'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>
      {rows.map(r=><tr key={r.case_id} className={filing===r?'selected-row':''}><td>
        <button className="link" aria-pressed={filing===r} onClick={()=>selectFiling(r)}>{r.filing}</button><small>{r.task}</small></td>
        <td>{formatSlot(r.before,r.current)}</td><td>{formatSlot(r.after,r.preview)}</td>
        <td><span className={r.gain<0 || (r.before&&!r.after)?'warning-label':r.gain>0?'slot-improvement':''}>
          {r.before&&!r.after?'Loses its slot':!r.before&&r.after?'Gets a slot':r.gain===0&&affected(r)?'Same time, different resource':r.effect}
        </span>{Boolean(r.gain) && <div className="wait-scale" aria-hidden="true"><i style={{width:Math.abs(r.gain)/maxChange*100+'%',background:r.gain>0?'#216343':'#965c0e'}}/></div>}</td></tr>)}
    </tbody></table></div>}
    {date && <details open={timelineOpen} onToggle={e=>setTimelineOpen(e.currentTarget.open)}><summary>{onlyScrutiny?'View clerk schedule':'View resource schedule'}</summary>
    {s.net!==0 && <p><b>{Math.abs(s.net)} minutes {s.net>0?'less':'more'} waiting in total</b> for the next task across those filings.</p>}
      <div className="head"><label>Day <select value={date} onChange={e=>setChosen(e.target.value)}>{dates.map(d=><option key={d}>{d}</option>)}</select></label></div>
      <div className="plans">{[['Current schedule','before'],['After resource changes','after']].map(([title,side])=><Timeline key={side} {...{title,side,date,lanes,rows:s.rows,resources:s.resources,start,end,selected:filing?.case_id}}/>)}</div></details>}

  </section>
}
function App(){
  const [props,setProps]=useState(null)
  useEffect(()=>{
    function render(e){if(e.source===parent&&e.data?.type==='streamlit:render')setProps(e.data.args)}
    window.addEventListener('message',render)
    const observer=new ResizeObserver(()=>send('setFrameHeight',{height:Math.ceil(document.querySelector('#root').getBoundingClientRect().height)+2}))
    observer.observe(document.querySelector('#root'))
    send('componentReady',{apiVersion:1})
    return ()=>{observer.disconnect();window.removeEventListener('message',render)}
  },[])
  if(!props)return null
  if(props.view==='scenario')return <Scenario {...props}/>
  if(props.view==='progress')return <CaseProgress stage={props.stage}/>
  if(props.view==='forecast')return <Forecast {...props}/>
  return <Overview {...props}/>
}
createRoot(document.getElementById('root')).render(<App/>)
