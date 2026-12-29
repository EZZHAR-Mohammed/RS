import { useEffect, useRef } from 'react'
import * as ec from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent, AriaComponent, ToolboxComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { Empty } from './ui'
import type { Nullable } from './api'

ec.use([BarChart, LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, AriaComponent, ToolboxComponent, SVGRenderer])

export function axisLabel(value:string|number){
  if(typeof value==='string'&&!/^-?\d+(\.\d+)?$/.test(value))return value
  return Number(value).toLocaleString('fr-FR',{maximumFractionDigits:5})
}

type Curve={name:string; data:Nullable[] | number[][]}
interface Props {label:string; x:(number|string)[]; series:Curve[]; kind?:'bar'|'line'|'scatter'; height?:number; xUnit?:string}
export default function Chart({label,x,series,kind='line',height=205,xUnit=''}:Props){
  const root=useRef<HTMLDivElement>(null)
  const hasData=series.some(s=>s.data.some(i=>i!=null))
  useEffect(()=>{
    const el=root.current
    if(!el||!hasData)return
    const plot=ec.init(el,undefined,{renderer:'svg'})
    const style={color:'#a4b2cc',fontSize:11}
    const axis={axisLabel:style,splitLine:{lineStyle:{color:'#28334b',type:'dashed'}},axisTick:{show:false},axisLine:{show:false}}
    const legend=series.length>1
    plot.setOption({
      animation:false,aria:{enabled:true,description:label},
      color:['#988aff','#4ce1ce','#ffbf75','#ee8cb3','#77aaff'],
      textStyle:{fontFamily:'system-ui'},
      grid:{top:legend?42:24,bottom:8,left:8,right:12,containLabel:true},
      legend:{show:legend,type:'scroll',left:2,right:35,top:0,textStyle:style,itemHeight:8,itemWidth:12},
      toolbox:{top:-2,right:0,feature:{saveAsImage:{name:label,title:'Exporter SVG',type:'svg',backgroundColor:'#111b30'}},iconStyle:{borderColor:'#b8c7e7'}},
      tooltip:{trigger:kind==='scatter'?'item':'axis',renderMode:'richText',confine:true,backgroundColor:'#0a1120',borderColor:'#343e5d',textStyle:{color:'#f5f7ff'}},
      xAxis:{...axis,type:kind==='scatter'?'value':'category',data:x,axisLabel:{...style,hideOverlap:true,formatter:(v:number|string)=>axisLabel(v)+xUnit},boundaryGap:kind==='bar'},
      yAxis:{...axis,type:'value',axisLabel:{...style,formatter:axisLabel},scale:kind==='scatter'},
      series:series.map(s=>({...s,type:kind,showSymbol:x.length<18,symbolSize:kind==='scatter'?12:6,barMaxWidth:46,
        itemStyle:{borderRadius:[4,4,0,0]},areaStyle:kind==='line'&&!legend?{opacity:.12}:undefined,
      })),
    })
    const ro=new ResizeObserver(()=>{plot.resize()})
    ro.observe(el)
    return ()=>{ro.disconnect();plot.dispose()}
  },[label,x,series,kind,hasData,xUnit])
  return hasData?<div className="chart" ref={root} style={{height}} role="img" aria-label={label}/>:<Empty>Aucune mesure disponible.</Empty>
}
