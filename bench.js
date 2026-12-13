const {Lab,ball,score}=require('./core')
const assert=require('node:assert/strict')
assert.equal(new Lab().evaluate().toFixed(6),(1/9).toFixed(6))
for(let c=0;c<18;c++)for(let i=1;i<=3;i++)assert.equal(Math.abs(ball(c,i)-ball(c,i-1)),1)
assert.ok(score([8,1,1,1],0)<score([1,3,4,3],0))
const points=[0,100,250,500,1000,2000,5000]
let csv='mode,seed,steps,accuracy\n'
for(const mode of ['active','greedy','blind','random','decoy']){
 const labs=Array.from({length:30},(_,i)=>new Lab(i+1,mode))
 for(const t of points){
  const vals=labs.map((l,i)=>{
   while(l.n<t)l.step()
   const v=l.evaluate()
   csv+= [mode,i+1,t,v].join(',')+'\n'
   return v
  })
  const mean=vals.reduce((a,b)=>a+b)/vals.length
  const sd=Math.sqrt(vals.reduce((s,x)=>s+(x-mean)**2,0)/(vals.length-1))
  console.log(mode,t,(100*mean).toFixed(2),(100*sd).toFixed(2))
 }
}
require('node:fs').writeFileSync('results.csv',csv)
