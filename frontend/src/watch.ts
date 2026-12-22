// Temps monotone par segments, y compris lors d'une relecture.
export class WatchClock {
  private total=0
  private from:number|null=null

  change(active:boolean,now=performance.now()){
    if(active && this.from===null) this.from=now
    if(!active && this.from!==null){
      this.total+=Math.max(0,now-this.from)
      this.from=null
    }
  }
  read(now=performance.now()){
    return Math.round(this.total+(this.from===null?0:Math.max(0,now-this.from)))
  }
}
