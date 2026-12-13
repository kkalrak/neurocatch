const N=9, K=4
function rng(seed){
 let a=seed|0
 return ()=>{a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}
}
function ball(c,t){
 let x=(c%N+(c<N?1:-1)*t+16)%16
 return Math.min(x,16-x)
}
function entropy(p){return -p.reduce((s,x)=>s+x*Math.log(x),0)}
// E[H(Categorical(theta))] under an integer Dirichlet posterior
const harmonic=[0]
function H(n){while(harmonic.length<=n)harmonic.push(harmonic.at(-1)+1/harmonic.length);return harmonic[n]}
function score(row,beta){
 const n=row.reduce((a,b)=>a+b),p=row.map(x=>x/n)
 const ambiguity=H(n)-p.reduce((s,x,i)=>s+x*H(row[i]),0)
 return ambiguity-beta*(entropy(p)-ambiguity)
}
class Brain{
 constructor(seed,beta=2){
  this.random=rng(seed);this.beta=beta
  this.counts=Array.from({length:2*N},()=>Array.from({length:N},()=>Array(K).fill(1)))
 }
 choose(c,training=true){
  let best=Infinity,actions=[]
  this.counts[c].forEach((row,a)=>{
   const v=score(row,training?this.beta:0)
   if(v<best-1e-10){best=v;actions=[a]}
   else if(Math.abs(v-best)<1e-10)actions.push(a)
  })
  return actions[Math.floor(this.random()*actions.length)]
 }
 observe(c,a,y){this.counts[c][a][y]++}
}
class Lab{
 constructor(seed=1,mode='active'){
  this.brain=new Brain(seed+10000,mode==='greedy'?0:2)
  this.env=rng(seed);this.mode=mode;this.hits=0;this.n=0
 }
 step(){
  const c=Math.floor(this.env()*2*N),noise=1+Math.floor(this.env()*3)
  const a=this.mode==='random'?Math.floor(this.brain.random()*N):this.brain.choose(c)
  const hit=a===ball(c,3),y=hit&&this.mode!=='blind'?0:this.mode==='decoy'&&a===4?2:noise
  if(this.mode!=='random')this.brain.observe(c,a,y)
  this.n++;this.hits+=Number(hit)
  return {c,a,hit,y}
 }
 // Exact frozen-policy accuracy, integrating over uniform tie breaks
 evaluate(){
  if(this.mode==='random')return 1/N
  return this.brain.counts.reduce((sum,rows,c)=>{
   const v=rows.map(r=>score(r,0)),min=Math.min(...v)
   const winners=v.map(x=>x-min<1e-10)
   return sum+Number(winners[ball(c,3)])/winners.filter(Boolean).length
  },0)/(2*N)
 }
}
if(typeof module!=='undefined')module.exports={Lab,Brain,ball,score}
