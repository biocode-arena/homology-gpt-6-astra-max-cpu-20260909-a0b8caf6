#define main search_program_main
#include "search.cpp"
#undef main
static uint64_t rngstate=4830912;
static uint32_t rnd(){rngstate^=rngstate<<13;rngstate^=rngstate>>7;rngstate^=rngstate<<17;return (uint32_t)rngstate;}
int main(){
 init_alphabet();omp_set_num_threads(1);
 vector<Seq> db;
 for(int i=0;i<97;i++){
  Seq s;s.id=to_string(i);s.number=i;int n=1+rnd()%250;
  for(int j=0;j<n;j++)s.aa.push_back(rnd()%21);
  if(i==96)s.aa.assign(8000,17);
  s.prepare();db.push_back(move(s));
 }
 vector<uint32_t> ids(db.size());iota(ids.begin(),ids.end(),0);
 size_t tests=0;
 for(int qi=0;qi<20;qi++){
  Seq q=qi<19?db[qi]:db[96];if(qi==19)q.aa.resize(6000);q.prepare();
  Profile p(q);
  if(qi%2){p.enriched=true;for(auto&r:p.row)for(int a=0;a<20;a++)r[a]=max(-12,min(12,(int)r[a]+(int)(rnd()%5)-2));p.statistics();}
  for(int rev=0;rev<2;rev++){
   auto v=sw_batch(p,db,ids,rev);auto w=sw_wide(p,db,ids,rev);
   vector<int> diagonals(ids.size(),0);auto band=band_filter(p,db,ids,diagonals);
   for(size_t j=0;j<db.size();j++){
    int s=sw_scalar(p,db[j],true,rev);
    if(qi<19&&!rev&&traceback(p,db[j]).score!=s){cerr<<"traceback score mismatch\n";return 1;}
    if(v[j]!=s||(s<32767&&w[j]!=s)||(!rev&&band[j]>s)){cerr<<"score mismatch q="<<qi<<" t="<<j<<" reverse="<<rev<<" scalar="<<s<<" byte="<<v[j]<<" wide="<<w[j]<<'\n';return 1;}
    tests++;
   }
  }
 }
 HitHeap heap;
 for(uint64_t i=0;i<12000;i++)heap.add({to_string(i),(float)(rnd()%10000),0,50,i});
 heap.index();
 for(uint64_t i=0;i<12000;i++)heap.add({to_string(i),20000+(float)i,0,50,i});
 sort(heap.hits.begin(),heap.hits.end(),better);
 for(int i=0;i<4000;i++)if(heap.hits[i].number!=(uint64_t)(11999-i)){cerr<<"heap test failed\n";return 1;}
 HitHeap weak;
 for(uint64_t i=0;i<10000;i++)weak.add({to_string(i),19.0f+i*.0005f,0,50,i});
 if(weak.hits.size()!=64){cerr<<"weak heap budget failed\n";return 1;}
 weak.index();
 for(uint64_t i=0;i<200;i++)weak.add({to_string(20000+i),30.0f+i,0,50,20000+i});
 for(auto &h:weak.hits)if(weak.positions.at(h.number)>=weak.hits.size()||weak.hits[weak.positions.at(h.number)].number!=h.number){cerr<<"heap index failed\n";return 1;}
 cerr<<"passed "<<tests<<" SIMD/scalar comparisons and bounded deduplicating heap checks\n";
}
