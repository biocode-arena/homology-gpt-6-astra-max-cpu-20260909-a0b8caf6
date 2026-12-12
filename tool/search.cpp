#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <queue>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
static const char *alphabet="ARNDCQEGHILKMFPSTWYVX";
static constexpr int A=21;
static const int8_t B[20][20]={
{4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0},
{-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3},
{-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3},
{-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3},
{0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
{-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2},
{-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2},
{0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3},
{-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3},
{-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3},
{-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1},
{-1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2},
{-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1},
{-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1},
{-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2},
{1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2},
{0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0},
{-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3},
{-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1},
{0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4}
};
static const double bg[20]={.074,.052,.045,.054,.025,.034,.054,.074,.026,.068,.099,.058,.025,.047,.039,.057,.051,.013,.032,.073};
static uint8_t amap[256];
static uint32_t triplet_hash[8000];
static void init_alphabet(){
 fill(begin(amap),end(amap),20);
 for(int i=0;i<21;i++){amap[(uint8_t)alphabet[i]]=i;amap[(uint8_t)tolower(alphabet[i])]=i;}
 amap['U']=amap['u']=4;amap['O']=amap['o']=11;
 amap['B']=amap['b']=2;amap['Z']=amap['z']=5;amap['J']=amap['j']=10;
 for(uint32_t i=0;i<8000;i++){uint32_t x=i+918213u;x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;triplet_hash[i]=x;}
}
struct Seq {
 string id;
 uint64_t number=0;
 vector<uint8_t> aa;
 array<float,20> freq{};
 array<uint32_t,16> sketch{};
 vector<uint8_t> bias;
 void prepare(){
  int n=aa.size(); array<int,20> counts{};
  for(auto a:aa)if(a<20)counts[a]++;
  int known=accumulate(counts.begin(),counts.end(),0);
  for(int a=0;a<20;a++)freq[a]=(counts[a]+1.0*bg[a])/(known+1.0);
  sketch.fill(UINT32_MAX);
  for(int i=0;i+2<n;i++)if(aa[i]<20&&aa[i+1]<20&&aa[i+2]<20){uint32_t h=triplet_hash[aa[i]*400+aa[i+1]*20+aa[i+2]];sketch[h>>28]=min(sketch[h>>28],h);}
  bias.assign(n,0);
  // Local excess substitution score relative to the background. Both
  // residues of an aligned pair contribute half of the rounded penalty.
  array<int,20> win{};int lo=0,hi=0;
  for(int i=0;i<n;i++){
   while(hi<min(n,i+21)){if(aa[hi]<20)win[aa[hi]]++;hi++;}
   while(lo<max(0,i-20)){if(aa[lo]<20)win[aa[lo]]--;lo++;}
   int a=aa[i];if(a>=20){bias[i]=0;continue;}
   double local=0,expected=0;int nw=0;
   for(int b=0;b<20;b++){local+=win[b]*B[a][b];nw+=win[b];expected+=bg[b]*B[a][b];}
   local-=B[a][a];nw--;
   double excess=nw>0?local/nw-expected:0;
   bias[i]=(uint8_t)min(5,max(0,(int)floor(excess+0.5)));
  }
 }
};
class Fasta {
 ifstream in; string line,pending;uint64_t number=0,bytes=0;bool prepare_sequences;
 bool get_line(){if(!getline(in,line)){if(in.bad())throw runtime_error("FASTA read error");return false;}bytes+=line.size()+1;return true;}
 public:
 explicit Fasta(const string &path,bool prepare=true):in(path),prepare_sequences(prepare){if(!in)throw runtime_error("cannot open FASTA: "+path);}
 bool ended()const{return pending.empty()&&in.eof();}
 uint64_t position()const{return bytes;}
 bool next(Seq &s){
  s=Seq();
  if(pending.empty()){
   while(get_line())if(!line.empty()&&line[0]=='>'){pending=line;break;}
  }
  if(pending.empty())return false;
  size_t begin=pending.find_first_not_of(" \t\r",1);
  if(begin==string::npos)throw runtime_error("empty FASTA identifier");
  size_t end=pending.find_first_of(" \t\r",begin);
  s.id=pending.substr(begin,end==string::npos?string::npos:end-begin);
  pending.clear();
  if(s.id.empty())throw runtime_error("empty FASTA identifier");
  while(get_line()){
   if(!line.empty()&&line[0]=='>'){pending=line;break;}
   if(!line.empty()&&line[0]==';')continue;
   for(unsigned char c:line)if((c>='A'&&c<='Z')||(c>='a'&&c<='z')||c=='*')s.aa.push_back(amap[c]);
  }
  if(s.aa.empty())s.aa.push_back(20);
  s.number=number++;if(prepare_sequences)s.prepare();return true;
 }
};
static vector<Seq> read_fasta(const string &f){Fasta reader(f);vector<Seq> result;unordered_set<string> seen;Seq s;while(reader.next(s))if(seen.insert(s.id).second)result.push_back(move(s));return result;}
struct Profile {
 vector<array<int8_t,21>> row;
 const Seq *seq=nullptr;
 bool enriched=false;
 int generation=0;
 double lambda=.267,logK=log(.041);
 array<array<float,32>,20> histogram{};
 explicit Profile(const Seq &s):row(s.aa.size()),seq(&s){
  for(size_t i=0;i<row.size();i++)for(int a=0;a<21;a++)
   row[i][a]=((a<20&&s.aa[i]<20)?B[s.aa[i]][a]:-4)-s.bias[i]/2;
  statistics();
 }
 void statistics(){
  for(auto &r:histogram)r.fill(0);
  for(auto &r:row)for(int a=0;a<20;a++)histogram[a][max(0,min(31,(int)r[a]+16))]+=1.0f/row.size();
 }
};
struct Hit {string id;float bits;int raw;uint32_t len;uint64_t number;};
static bool better(const Hit &a,const Hit &b){return a.bits>b.bits||(a.bits==b.bits&&a.id<b.id);}
struct TrainingHit {Seq target;float bits;};
static bool train_better(const TrainingHit&a,const TrainingHit&b){return a.bits>b.bits;}
struct HitHeap {
 vector<Hit> hits;
 vector<TrainingHit> training;
 unordered_map<uint64_t,uint32_t> positions;
 bool indexed=false;
 double floor_bits()const{
  if(hits.size()<64)return 19;
  return max(19.0,hits.size()<4000?min(25.0,(double)hits.front().bits):(double)hits.front().bits);
 }
 void exchange(size_t a,size_t b){swap(hits[a],hits[b]);if(indexed){positions[hits[a].number]=a;positions[hits[b].number]=b;}}
 void down(size_t p){
  while(p*2+1<hits.size()){
   size_t c=p*2+1;if(c+1<hits.size()&&better(hits[c],hits[c+1]))c++;
   if(!better(hits[p],hits[c]))break;exchange(p,c);p=c;
  }
 }
 void index(){if(indexed)return;positions.reserve(min((size_t)5500,max((size_t)128,hits.size()*2)));for(size_t i=0;i<hits.size();i++)positions[hits[i].number]=i;indexed=true;}
 void add(Hit h){
  size_t limit=h.bits>=25?4000:64;
  if(hits.size()>=limit&&!better(h,hits.front()))return;
  if(indexed){auto it=positions.find(h.number);if(it!=positions.end()){size_t p=it->second;if(better(h,hits[p])){hits[p]=move(h);down(p);}return;}}
  if(hits.size()<limit){
   size_t p=hits.size();hits.push_back(move(h));if(indexed)positions[hits[p].number]=p;
   while(p>0&&better(hits[(p-1)/2],hits[p])){exchange(p,(p-1)/2);p=(p-1)/2;}
  }else{
   if(indexed){positions.erase(hits.front().number);positions[h.number]=0;}
   hits.front()=move(h);down(0);
  }
 }
 void train(const Seq&t,float bits){
  if(bits<33)return;
  if(training.size()==64&&bits<=training.front().bits)return;
  for(auto &old:training){
   int same=0,valid=0;
   for(int k=0;k<16;k++)if(t.sketch[k]!=UINT32_MAX&&old.target.sketch[k]!=UINT32_MAX){valid++;same+=t.sketch[k]==old.target.sketch[k];}
   if(valid>=12&&same>=11){
    if(bits>old.bits){old={t,bits};make_heap(training.begin(),training.end(),train_better);}
    return;
   }
  }
  if(training.size()<64){training.push_back({t,bits});push_heap(training.begin(),training.end(),train_better);}
  else if(bits>training.front().bits){pop_heap(training.begin(),training.end(),train_better);training.back()={t,bits};push_heap(training.begin(),training.end(),train_better);}
 }
};
static vector<int> sw_wide(const Profile&q,const vector<Seq>&db,const vector<uint32_t>&ids,bool reverse=false){
 vector<int> scores(ids.size());
 for(size_t start=0;start<ids.size();start+=16){
  int lanes=min((size_t)16,ids.size()-start),len=0;
  for(int z=0;z<lanes;z++)len=max(len,(int)db[ids[start+z]].aa.size());
  vector<__m128i> c1(len),c2(len);vector<__m256i> penalty(len),oddpenalty(len),H(len+1),E(len+1);
  alignas(32) uint8_t b1[16],b2[16];alignas(32) int16_t pen[16],odd[16],out[16];
  for(int j=0;j<len;j++){
   for(int z=0;z<16;z++){
    int a=20,p=0;
    if(z<lanes){auto&t=db[ids[start+z]];if(j<(int)t.aa.size()){int k=reverse?(int)t.aa.size()-1-j:j;a=t.aa[k];p=t.bias[k];}}
    b1[z]=a<16?a:128;b2[z]=a>=16?a-16:128;pen[z]=p/2;odd[z]=(p+1)/2;
   }
   c1[j]=_mm_load_si128((__m128i*)b1);c2[j]=_mm_load_si128((__m128i*)b2);penalty[j]=_mm256_load_si256((__m256i*)pen);oddpenalty[j]=_mm256_load_si256((__m256i*)odd);
  }
  __m256i zero=_mm256_setzero_si256(),go=_mm256_set1_epi16(12),ge=_mm256_set1_epi16(1),best=zero;
  fill(H.begin(),H.end(),zero);fill(E.begin(),E.end(),zero);
  for(size_t i=0;i<q.row.size();i++){
   for(int a=0;a<16;a++){b1[a]=q.row[i][a];b2[a]=a<5?q.row[i][a+16]:-4;}
   __m128i p1=_mm_load_si128((__m128i*)b1),p2=_mm_load_si128((__m128i*)b2);
   auto &targetpen=(q.seq->bias[i]&1)?oddpenalty:penalty;
   __m256i diag=zero,left=zero,f=zero;
   for(int j=0;j<len;j++){
    __m256i old=H[j+1];
    __m256i e=_mm256_max_epi16(_mm256_subs_epu16(old,go),_mm256_subs_epu16(E[j+1],ge));
    f=_mm256_max_epi16(_mm256_subs_epu16(left,go),_mm256_subs_epu16(f,ge));
    __m128i bytes=_mm_or_si128(_mm_shuffle_epi8(p1,c1[j]),_mm_shuffle_epi8(p2,c2[j]));
    __m256i sc=_mm256_sub_epi16(_mm256_cvtepi8_epi16(bytes),targetpen[j]);
    __m256i h=_mm256_max_epi16(zero,_mm256_adds_epi16(diag,sc));h=_mm256_max_epi16(h,_mm256_max_epi16(e,f));
    diag=old;left=h;H[j+1]=h;E[j+1]=e;best=_mm256_max_epi16(best,h);
   }
  }
  _mm256_store_si256((__m256i*)out,best);
  for(int z=0;z<lanes;z++)scores[start+z]=out[z];
 }
 return scores;
}
static int sw_scalar(const Profile &q,const Seq &t,bool correct=true,bool reverse=false);
// Original inter-sequence SIMD dynamic program. A vector contains one cell
// from each of 32 independent targets. Unsigned saturation detects the few
// strong matches that need an exact, wider calculation.
static vector<int> sw_batch(const Profile &q,const vector<Seq>&db,const vector<uint32_t>&ids,bool reverse=false){
 const int N=ids.size();vector<int> scores(N);
 for(int start=0;start<N;start+=32){
  int lanes=min(32,N-start),len=0;
  for(int z=0;z<lanes;z++)len=max(len,(int)db[ids[start+z]].aa.size());
  vector<__m256i> codes1(len),codes2(len),penalty(len),oddpenalty(len),H(len+1),E(len+1);
  alignas(32) uint8_t bytes[32];
  alignas(32) uint8_t bytes2[32],pen[32],odd[32];
  for(int j=0;j<len;j++){
   for(int z=0;z<32;z++){
    int a=20,p=0;
    if(z<lanes&&j<(int)db[ids[start+z]].aa.size()){
     auto &t=db[ids[start+z]];
     int k=reverse?(int)t.aa.size()-1-j:j;
     a=t.aa[k];p=t.bias[k];
    }
    bytes[z]=a<16?a:128;bytes2[z]=a>=16?a-16:128;pen[z]=p/2;odd[z]=(p+1)/2;
   }
   codes1[j]=_mm256_load_si256((__m256i*)bytes);
   codes2[j]=_mm256_load_si256((__m256i*)bytes2);
   penalty[j]=_mm256_load_si256((__m256i*)pen);
   oddpenalty[j]=_mm256_load_si256((__m256i*)odd);
  }
  const __m256i zero=_mm256_setzero_si256(),go=_mm256_set1_epi8(12),ge=_mm256_set1_epi8(1),bias=_mm256_set1_epi8(16);
  fill(H.begin(),H.end(),zero);fill(E.begin(),E.end(),zero);
  __m256i best=zero;
  for(size_t i=0;i<q.row.size();i++){
   __m256i diag=zero,left=zero,F=zero;
   for(int a=0;a<16;a++){bytes[a]=bytes[a+16]=q.row[i][a]+16;bytes2[a]=bytes2[a+16]=a<5?q.row[i][a+16]+16:12;}
   __m256i p1=_mm256_load_si256((__m256i*)bytes),p2=_mm256_load_si256((__m256i*)bytes2);
   auto &targetpen=(q.seq->bias[i]&1)?oddpenalty:penalty;
   for(int j=0;j<len;j++){
    __m256i old=H[j+1];
    __m256i e=_mm256_max_epu8(_mm256_subs_epu8(old,go),_mm256_subs_epu8(E[j+1],ge));
    F=_mm256_max_epu8(_mm256_subs_epu8(left,go),_mm256_subs_epu8(F,ge));
    __m256i sc=_mm256_or_si256(_mm256_shuffle_epi8(p1,codes1[j]),_mm256_shuffle_epi8(p2,codes2[j]));
    sc=_mm256_subs_epu8(sc,targetpen[j]);
    __m256i h=_mm256_subs_epu8(_mm256_adds_epu8(diag,sc),bias);
    h=_mm256_max_epu8(h,_mm256_max_epu8(e,F));
    diag=old;left=h;H[j+1]=h;E[j+1]=e;best=_mm256_max_epu8(best,h);
   }
  }
  _mm256_store_si256((__m256i*)bytes,best);
  for(int z=0;z<lanes;z++)scores[start+z]=bytes[z];
 }
 vector<uint32_t> overflow,which;
 for(size_t i=0;i<scores.size();i++)if(scores[i]>=239){overflow.push_back(ids[i]);which.push_back(i);}
 if(!overflow.empty()){
  auto wide=sw_wide(q,db,overflow,reverse);
  for(size_t i=0;i<wide.size();i++)scores[which[i]]=wide[i]>=32767?sw_scalar(q,db[overflow[i]],true,reverse):wide[i];
 }
 return scores;
}
static int sw_scalar(const Profile &q,const Seq &t,bool correct,bool reverse){
 int n=t.aa.size();vector<int> H(n+1),E(n+1);int best=0;
 for(size_t i=0;i<q.row.size();i++){
  int diag=0,left=0,f=0;
  for(int j=1;j<=n;j++){
   int k=reverse?n-j:j-1;int old=H[j];
   E[j]=max(old-12,E[j]-1);f=max(left-12,f-1);
   int score=q.row[i][t.aa[k]];
   if(correct)score-=(t.bias[k]+(q.seq->bias[i]&1))/2;
   int h=max({0,diag+score,E[j],f});
   diag=old;H[j]=left=h;best=max(best,h);
  }
 }
 return best;
}
// Composition-dependent extreme-value scaling: solve the positive root of
// E[exp(lambda*S)] = 1 using independent residue frequencies. Only downward
// corrections are applied to the standard BLOSUM62 scale.
static double comp_factor(const Profile &q,const Seq &t){
 double hist[32]={};
 for(int a=0;a<20;a++)for(int s=0;s<32;s++)hist[s]+=q.histogram[a][s]*t.freq[a];
 double lo=0.0001,hi=.324;
 for(int k=0;k<13;k++){
  double m=(lo+hi)*.5,base=exp(-16*m),step=exp(m),sum=0;
  for(int s=0;s<32;s++){sum+=hist[s]*base;base*=step;}
  if(sum>1)hi=m;else lo=m;
 }
 return min(1.0,(lo+hi)*.5/.3176);
}
static double bit_score(int score,const Profile&q,const Seq&t,double *scale=nullptr){
 double factor=comp_factor(q,t);
 if(scale)*scale=q.lambda*factor/log(2.0);
 double lengthpen=.5*log2(max(1.0,(double)t.aa.size()/q.row.size()));
 return (q.lambda*factor*score-q.logK)/log(2.0)-lengthpen-log2(1.0+q.generation);
}
static void record_hit(const Profile&q,const Seq&t,int raw,double bits,HitHeap &heap){
 if(bits<heap.floor_bits())return;
 heap.add({t.id,(float)bits,raw,(uint32_t)t.aa.size(),t.number});
 if(!q.enriched&&t.id!=q.seq->id)heap.train(t,bits);
}
static void score_candidates(const Profile&q,const vector<Seq>&db,const vector<uint32_t>&ids,HitHeap &heap){
 auto scores=sw_batch(q,db,ids);
 vector<uint32_t> selected;vector<int> raw;vector<double> bits,scales;
 double floorbits=heap.floor_bits();
 for(size_t i=0;i<ids.size();i++){
  int score=scores[i];if(score<32)continue;
  if((q.lambda*score-q.logK)/log(2.0)-log2(1.0+q.generation)<floorbits)continue;
  double scale=0,b=bit_score(score,q,db[ids[i]],&scale);if(b<floorbits)continue;
  selected.push_back(ids[i]);raw.push_back(score);bits.push_back(b);scales.push_back(scale);
 }
 auto reverse=sw_batch(q,db,selected,true);
 for(size_t i=0;i<selected.size();i++){
  auto &t=db[selected[i]];
  double reversebits=bits[i]+(reverse[i]-raw[i])*scales[i];
  double nullupper=log2((double)q.row.size()*t.aa.size())+3;
  double adjusted=bits[i]-max(0.0,reversebits-nullupper);
  record_hit(q,t,raw[i],adjusted,heap);
 }
}
static void exhaustive(const vector<Profile>&profiles,const vector<Seq>&db,vector<HitHeap>&results,bool second=false){
 vector<uint32_t> ids(db.size());iota(ids.begin(),ids.end(),0);
 stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){return db[a].aa.size()<db[b].aa.size();});
 atomic<int> done{0};auto start=Clock::now();
 #pragma omp parallel for schedule(dynamic,1)
 for(size_t qi=0;qi<profiles.size();qi++){
  auto &p=profiles[qi];if(second&&!p.enriched)continue;
  score_candidates(p,db,ids,results[qi]);
  int d=++done;
  if(d%max(1,(int)profiles.size()/10)==0){
   #pragma omp critical(log)
   cerr<<"aligned "<<d<<"/"<<profiles.size()<<" queries in "<<chrono::duration<double>(Clock::now()-start).count()<<" s\n";
  }
 }
}
// Spaced reduced-alphabet seeds, with a small score-bounded neighborhood.
static const uint8_t red[21]={0,1,2,3,4,5,3,6,7,8,8,1,8,9,10,11,11,12,9,8,15};
static constexpr int SHAPES=4;
static const int shape[SHAPES][6]={{0,1,2,4,6,8},{0,2,3,5,7,8},{0,1,4,6,9,11},{0,3,5,6,9,11}};
static const int spans[SHAPES]={9,9,12,12};
static constexpr uint32_t KEYS=4826809; // 13^6
struct SeedIndex {
 vector<uint32_t> offsets;
 vector<uint64_t> entries;
 int pat;
 static uint32_t packed_key(const Seq&s,int p,int pat){
  uint32_t k=0,distinct=0;
  for(int j=0;j<6;j++){auto a=s.aa[p+shape[pat][j]];if(a>=20||s.bias[p+shape[pat][j]]>=4)return UINT32_MAX;k=(k<<4)|red[a];distinct|=1u<<red[a];}
  return __builtin_popcount(distinct)<3?UINT32_MAX:k;
 }
 static uint32_t compact(uint32_t k){
  return (k>>20)*371293u+((k>>16)&15)*28561u+((k>>12)&15)*2197u+((k>>8)&15)*169u+((k>>4)&15)*13u+(k&15);
 }
 static uint32_t key(const Seq&s,int p,int pat){uint32_t k=packed_key(s,p,pat);return k==UINT32_MAX?k:compact(k);}
 static int keys(const Profile&q,int p,int pat,uint32_t*out){
  const Seq&s=*q.seq;
  uint32_t original=packed_key(s,p,pat);if(original==UINT32_MAX)return 0;
  int groups[6][2],loss[6][2];uint32_t base=0;
  for(int j=0;j<6;j++){
   int pos=p+shape[pat][j];int score[13];fill(score,score+13,-100);
   for(int a=0;a<20;a++)score[red[a]]=max(score[red[a]],(int)q.row[pos][a]);
   int best=0;for(int g=1;g<13;g++)if(score[g]>score[best])best=g;
   base=(base<<4)|best;
   for(int k=0;k<2;k++){
    int next=-1;for(int g=0;g<13;g++)if(g!=best&&(k==0||g!=groups[j][0])&&(next<0||score[g]>score[next]))next=g;
    groups[j][k]=next;loss[j][k]=score[best]-score[next];
   }
  }
  pair<int,uint32_t> variants[80];int n=0;
  variants[n++]={0,base};
  int maxloss=q.enriched?5:3;
  for(int j=0;j<6;j++)for(int k=0;k<2;k++)if(loss[j][k]<=maxloss){
   uint32_t mask=15u<<(4*(5-j));
   variants[n++]={loss[j][k],(base&~mask)|((uint32_t)groups[j][k]<<(4*(5-j)))};
  }
  if(q.enriched)for(int j=0;j<6;j++)for(int k=j+1;k<6;k++)if(loss[j][0]+loss[k][0]<=maxloss){
   uint32_t mask=(15u<<(4*(5-j)))|(15u<<(4*(5-k)));
   variants[n++]={loss[j][0]+loss[k][0],(base&~mask)|((uint32_t)groups[j][0]<<(4*(5-j)))|((uint32_t)groups[k][0]<<(4*(5-k)))};
  }
  sort(variants,variants+n);int count=0;
  out[count++]=original;
  int limit=q.enriched?10:4;
  for(int i=0;i<n&&count<limit;i++){
   uint32_t key=variants[i].second;bool found=false;
   for(int k=0;k<count;k++)if(out[k]==key)found=true;
   if(!found)out[count++]=key;
  }
  for(int k=0;k<count;k++)out[k]=compact(out[k]);
  return count;
 }
 SeedIndex(const vector<Profile>&q,int p,bool second):offsets(KEYS+1,0),pat(p){
  struct Entry {uint32_t key;uint64_t value;};
  vector<vector<Entry>> tmp(omp_get_max_threads());
  #pragma omp parallel for schedule(dynamic,8)
  for(uint32_t qi=0;qi<q.size();qi++){
   if(second&&!q[qi].enriched)continue;
   auto &v=tmp[omp_get_thread_num()];uint32_t kk[16];
   for(int i=0;i+spans[pat]<=(int)q[qi].row.size();i++){
    int nk=keys(q[qi],i,pat,kk);
    for(int k=0;k<nk;k++)v.push_back({kk[k],((uint64_t)qi<<32)|(uint32_t)i});
   }
  }
  for(auto &v:tmp)for(auto &e:v)offsets[e.key+1]++;
  for(uint32_t i=1;i<=KEYS;i++)offsets[i]+=offsets[i-1];
  entries.resize(offsets.back());vector<uint32_t> cursor=offsets;
  for(auto &v:tmp)for(auto&e:v)entries[cursor[e.key]++]=e.value;
 }
};
struct Candidate {uint32_t qi,ti;int diagonal;};
// A narrow affine-gap dynamic program around the strongest seed diagonal.
// This is only a filter; reported hits are rescored by the full recurrence.
static vector<int> band_filter(const Profile&q,const vector<Seq>&db,const vector<uint32_t>&ids,const vector<int>&diagonals){
 constexpr int half=48,width=2*half+1;
 int m=q.row.size();vector<int> scores(ids.size());
 for(size_t start=0;start<ids.size();start+=32){
  int lanes=min((size_t)32,ids.size()-start),len=m+width-1;
  vector<__m256i> c1(len),c2(len),penalty(len),oddpenalty(len),H(width+1),E(width+1);
  alignas(32) uint8_t b1[32],b2[32],pen[32],odd[32];
  for(int j=0;j<len;j++){
   for(int z=0;z<32;z++){
    int a=20,p=0;
    if(z<lanes){auto&t=db[ids[start+z]];int k=diagonals[start+z]-half+j;if(k>=0&&k<(int)t.aa.size()){a=t.aa[k];p=t.bias[k];}}
    b1[z]=a<16?a:128;b2[z]=a>=16?a-16:128;pen[z]=p/2;odd[z]=(p+1)/2;
   }
   c1[j]=_mm256_load_si256((__m256i*)b1);c2[j]=_mm256_load_si256((__m256i*)b2);penalty[j]=_mm256_load_si256((__m256i*)pen);oddpenalty[j]=_mm256_load_si256((__m256i*)odd);
  }
  __m256i zero=_mm256_setzero_si256(),go=_mm256_set1_epi8(12),ge=_mm256_set1_epi8(1),bias=_mm256_set1_epi8(16),best=zero;
  fill(H.begin(),H.end(),zero);fill(E.begin(),E.end(),zero);
  for(int i=0;i<m;i++){
   for(int a=0;a<16;a++){b1[a]=b1[a+16]=q.row[i][a]+16;b2[a]=b2[a+16]=a<5?q.row[i][a+16]+16:12;}
   __m256i p1=_mm256_load_si256((__m256i*)b1),p2=_mm256_load_si256((__m256i*)b2),left=zero,f=zero;
   auto &targetpen=(q.seq->bias[i]&1)?oddpenalty:penalty;
   for(int j=0;j<width;j++){
    __m256i up=H[j+1];
    __m256i e=_mm256_max_epu8(_mm256_subs_epu8(up,go),_mm256_subs_epu8(E[j+1],ge));
    f=_mm256_max_epu8(_mm256_subs_epu8(left,go),_mm256_subs_epu8(f,ge));
    __m256i sc=_mm256_or_si256(_mm256_shuffle_epi8(p1,c1[i+j]),_mm256_shuffle_epi8(p2,c2[i+j]));
    sc=_mm256_subs_epu8(sc,targetpen[i+j]);
    __m256i h=_mm256_subs_epu8(_mm256_adds_epu8(H[j],sc),bias);h=_mm256_max_epu8(h,_mm256_max_epu8(e,f));
    left=H[j]=h;E[j]=e;best=_mm256_max_epu8(best,h);
   }
  }
  _mm256_store_si256((__m256i*)b1,best);for(int z=0;z<lanes;z++)scores[start+z]=b1[z];
 }
 return scores;
}
static int ungapped(const Profile&q,const Seq&t,int qp,int tp,int span){
 int score=0;
 int end=min((int)q.row.size()-qp,(int)t.aa.size()-tp);
 end=min(end,span);
 for(int k=0;k<end;k++)score+=q.row[qp+k][t.aa[tp+k]]-(t.bias[tp+k]+(q.seq->bias[qp+k]&1))/2;
 int run=0,right=0;
 for(int k=end;qp+k<(int)q.row.size()&&tp+k<(int)t.aa.size();k++){
  run+=q.row[qp+k][t.aa[tp+k]]-(t.bias[tp+k]+(q.seq->bias[qp+k]&1))/2;
  right=max(right,run);if(right-run>15)break;
 }
 run=0;int left=0;
 for(int k=1;qp-k>=0&&tp-k>=0;k++){
  run+=q.row[qp-k][t.aa[tp-k]]-(t.bias[tp-k]+(q.seq->bias[qp-k]&1))/2;
  left=max(left,run);if(left-run>15)break;
 }
 return score+left+right;
}
static void seeded(const vector<Profile>&q,const vector<Seq>&db,const vector<SeedIndex>&idx,vector<HitHeap>&results,bool second=false,int patterns=3,int configured_threshold=0){
 auto start=Clock::now();int nt=omp_get_max_threads();vector<vector<Candidate>> lists(nt);
 int threshold=second?32:30;if(const char *v=getenv("PROTEIN_SEARCH_FILTER"))threshold=max(16,atoi(v));
 if(configured_threshold)threshold=max(threshold,configured_threshold);
 patterns=min(patterns,(int)idx.size());
 #pragma omp parallel
 {
  auto &list=lists[omp_get_thread_num()];vector<int> best(q.size(),0),diagonal(q.size(),0);vector<uint32_t> touched;
  #pragma omp for schedule(dynamic,16)
  for(uint32_t ti=0;ti<db.size();ti++){
   auto &t=db[ti];touched.clear();
   for(int ip=0;ip<patterns;ip++){auto &ix=idx[ip];for(int tp=0;tp+spans[ix.pat]<=(int)t.aa.size();tp++){
    auto key=SeedIndex::key(t,tp,ix.pat);if(key==UINT32_MAX)continue;
    uint32_t lo=ix.offsets[key],hi=ix.offsets[key+1];
    for(uint32_t k=lo;k<hi;k++){
     auto e=ix.entries[k];uint32_t qi=e>>32,qp=(uint32_t)e;
     if(best[qi]>=80)continue;
     int score=ungapped(q[qi],t,qp,tp,spans[ix.pat]);
     if(score>=threshold&&score>best[qi]){if(!best[qi])touched.push_back(qi);best[qi]=score;diagonal[qi]=tp-(int)qp;}
    }
   }
   }
   for(auto qi:touched){list.push_back({qi,ti,diagonal[qi]});best[qi]=0;}
  }
 }
 vector<vector<pair<uint32_t,int>>> candidates(q.size());size_t count=0;
 for(auto &list:lists){count+=list.size();for(auto &c:list)candidates[c.qi].push_back({c.ti,c.diagonal});vector<Candidate>().swap(list);}
 cerr<<"seed filter: "<<count<<" candidate pairs in "<<chrono::duration<double>(Clock::now()-start).count()<<" s\n";
 #pragma omp parallel for schedule(dynamic,1)
 for(uint32_t qi=0;qi<q.size();qi++){
  if(second&&!q[qi].enriched)continue;
  auto &c=candidates[qi];
  sort(c.begin(),c.end(),[&](auto a,auto b){return db[a.first].aa.size()!=db[b.first].aa.size()?db[a.first].aa.size()<db[b.first].aa.size():a.first<b.first;});
  vector<uint32_t> ids,full;vector<int> diagonals;
  for(auto &x:c){if(db[x.first].aa.size()<=128)full.push_back(x.first);else {ids.push_back(x.first);diagonals.push_back(x.second);}}
  auto &p=q[qi];
  double floorbits=max(25.0,results[qi].floor_bits());
  int cutoff=max(25,(int)floor(((floorbits+log2(1.0+p.generation))*log(2.0)+p.logK)/p.lambda)-8);
  auto bands=band_filter(p,db,ids,diagonals);vector<uint8_t> chosen(ids.size(),0);
  for(size_t i=0;i<ids.size();i++){
   if(bands[i]>=239||(bands[i]>=cutoff&&(bands[i]>=80||bit_score(bands[i]+8,p,db[ids[i]])>=floorbits))){full.push_back(ids[i]);chosen[i]=1;}
  }
  if(results[qi].floor_bits()<25){
   vector<uint32_t> order(ids.size());iota(order.begin(),order.end(),0);size_t k=min((size_t)64,order.size());
   partial_sort(order.begin(),order.begin()+k,order.end(),[&](auto a,auto b){return bands[a]!=bands[b]?bands[a]>bands[b]:ids[a]<ids[b];});
   for(size_t j=0;j<k;j++)if(!chosen[order[j]])full.push_back(ids[order[j]]);
  }
  sort(full.begin(),full.end(),[&](auto a,auto b){return db[a].aa.size()!=db[b].aa.size()?db[a].aa.size()<db[b].aa.size():a<b;});
  score_candidates(p,db,full,results[qi]);
 }
 cerr<<"chunk search finished in "<<chrono::duration<double>(Clock::now()-start).count()<<" s\n";
}
struct Alignment {vector<uint8_t> aligned;int score=0,covered=0,matches=0;};
static Alignment traceback(const Profile&q,const Seq&t){
 int m=q.row.size(),n=t.aa.size();Alignment result;result.aligned.assign(m,20);
 if((uint64_t)(m+1)*(n+1)>100000000)return result;
 vector<uint8_t> trace((size_t)(m+1)*(n+1));vector<int> H(n+1),E(n+1);int bi=0,bj=0;
 for(int i=1;i<=m;i++){
  int diag=0,left=0,f=0;
  for(int j=1;j<=n;j++){
   int old=H[j];uint8_t tr=0;
   if(old-12>=E[j]-1){E[j]=old-12;tr|=4;}else E[j]--;
   if(left-12>=f-1){f=left-12;tr|=8;}else f--;
   int h=diag+q.row[i-1][t.aa[j-1]]-(t.bias[j-1]+(q.seq->bias[i-1]&1))/2,dir=1;
   if(E[j]>h){h=E[j];dir=2;}if(f>h){h=f;dir=3;}if(h<=0){h=0;dir=0;}
   trace[(size_t)i*(n+1)+j]=tr|dir;
   diag=old;left=H[j]=h;
   if(h>result.score){result.score=h;bi=i;bj=j;}
  }
 }
 int i=bi,j=bj,state=0;
 while(i>0&&j>0){
  uint8_t tr=trace[(size_t)i*(n+1)+j];
  int dir=state?state:tr&3;if(!dir)break;
  if(dir==1){result.aligned[i-1]=t.aa[j-1];result.covered++;result.matches+=q.seq->aa[i-1]==t.aa[j-1];i--;j--;state=0;}
  else if(dir==2){state=(tr&4)?0:2;i--;}
  else {state=(tr&8)?0:3;j--;}
 }
 return result;
}
static bool enrich(Profile &p,HitHeap&r,uint64_t dbres,double inclusion=0.0001){
 int m=p.row.size();if(m<30)return false;
 double minimum=log2(max(1.0,(double)m*dbres/inclusion));minimum=max(37.0,minimum);
 sort(r.training.begin(),r.training.end(),train_better);
 vector<vector<uint8_t>> aligned;aligned.push_back(p.seq->aa);
 for(auto &h:r.training){
  if(h.bits<minimum)continue;
  auto a=traceback(p,h.target);
  if(a.covered<min(40,m)||a.covered<.45*m)continue;
  bool duplicate=false;
  for(auto &old:aligned){int same=0,total=0;for(int i=0;i<m;i++)if(a.aligned[i]<20&&old[i]<20){total++;same+=a.aligned[i]==old[i];}if(total>0&&same>.9*total){duplicate=true;break;}}
  if(!duplicate)aligned.push_back(move(a.aligned));
  if(aligned.size()>=33)break;
 }
 if(aligned.size()<2)return false;
 int n=aligned.size();vector<double> weights(n,0);
 for(int i=0;i<m;i++){
  int counts[20]={};int distinct=0;
  for(auto &a:aligned)if(a[i]<20)counts[a[i]]++;
  for(int a=0;a<20;a++)distinct+=counts[a]>0;
  if(!distinct)continue;
  for(int s=0;s<n;s++)if(aligned[s][i]<20)weights[s]+=1.0/(distinct*counts[aligned[s][i]]);
 }
 double total=accumulate(weights.begin(),weights.end(),0.0);
 for(auto &w:weights)w/=max(1e-10,total);
 // Keep the query anchored even when a large, closely related subgroup is present.
 if(weights[0]<.15){double scale=.85/(1-weights[0]);for(int s=1;s<n;s++)weights[s]*=scale;weights[0]=.15;}
 double transition[20][20];
 for(int a=0;a<20;a++){
  double z=0;for(int b=0;b<20;b++){transition[a][b]=bg[b]*exp(.3176*B[a][b]);z+=transition[a][b];}
  for(int b=0;b<20;b++)transition[a][b]/=z;
 }
 double neff=min(8.0,1.0+sqrt(n-1.0));
 int changed=0;
 for(int i=0;i<m;i++){
  double counts[20]={},sum=0;int covered=0;
  for(int s=0;s<n;s++)if(aligned[s][i]<20){counts[aligned[s][i]]+=weights[s];sum+=weights[s];covered++;}
  if(covered<2||sum<.35)continue;
  for(int a=0;a<20;a++)counts[a]/=sum;
  for(int b=0;b<20;b++){
   double prior=0;for(int a=0;a<20;a++)prior+=counts[a]*transition[a][b];
   double prob=(neff*counts[b]+6*prior)/(neff+6);
   int score=(int)lround(log(max(1e-8,prob)/bg[b])/.3176)-p.seq->bias[i]/2;
   p.row[i][b]=max(-12,min(12,score));
  }
  changed++;
 }
 if(changed<m*.3)return false;
 p.enriched=true;p.generation++;p.statistics();return true;
}
static void calibrate(Profile&p,const vector<Seq>&db,const vector<uint32_t>&ids){
 if(ids.size()<100)return;
 auto scores=sw_batch(p,db,ids,true);vector<double> s(scores.size()),mn(scores.size());
 double mean=0;
 for(size_t i=0;i<s.size();i++){auto&t=db[ids[i]];s[i]=scores[i]*comp_factor(p,t);mn[i]=(double)p.row.size()*t.aa.size();mean+=s[i];}
 mean/=s.size();double lo=.12,hi=.45;
 for(int it=0;it<24;it++){
  double lambda=(lo+hi)*.5,sum=0,sumS=0;
  for(size_t i=0;i<s.size();i++){double w=mn[i]*exp(-lambda*s[i]);sum+=w;sumS+=w*s[i];}
  double derivative=1/lambda-mean+sumS/max(1e-100,sum);
  if(derivative>0)lo=lambda;else hi=lambda;
 }
 double lambda=min(.32,max(.18,(lo+hi)*.5));
 double sum=0;vector<double> tail;
 for(size_t i=0;i<s.size();i++){sum+=mn[i]*exp(-lambda*s[i]);tail.push_back(lambda*s[i]-log(mn[i]));}
 double logK=log(s.size()/max(1e-100,sum));sort(tail.begin(),tail.end());
 for(double frac:{.9,.95,.98})logK=max(logK,tail[min(tail.size()-1,(size_t)(frac*tail.size()))]+log(-log(frac)));
 p.lambda=lambda;p.logK=logK;
}
static void write_results(const string &path,const vector<Seq>&q,vector<HitHeap>&r,uint64_t residues){
 ofstream out(path);if(!out)throw runtime_error("cannot write output: "+path);
 char number[128];size_t hits=0;
 for(size_t i=0;i<q.size();i++){
  auto &h=r[i].hits;sort(h.begin(),h.end(),better);unordered_set<string> used;
  for(auto &x:h){
   if(!used.insert(x.id).second)continue;
   double e=max(1e-300,(double)q[i].aa.size()*(double)residues*exp2(-x.bits));
   snprintf(number,sizeof(number),"\t%.6g\t%.4f\n",e,x.bits);
   out<<q[i].id<<'\t'<<x.id<<number;hits++;
  }
 }
 if(!out)throw runtime_error("writing output failed");
 cerr<<"wrote "<<hits<<" hits\n";
}
int main(int argc,char **argv){
 try {
  if(argc!=5){cerr<<"usage: protein-search queries.faa db.faa out.tsv threads\n";return 2;}
  int threads=max(1,atoi(argv[4]));omp_set_dynamic(0);omp_set_num_threads(threads);init_alphabet();
  auto start=Clock::now();auto q=read_fasta(argv[1]);if(q.empty())throw runtime_error("no query sequences");
  vector<Profile> profiles;profiles.reserve(q.size());for(auto&s:q)profiles.emplace_back(s);
  vector<HitHeap> results(q.size());vector<Seq> db,sample;Seq first_target;uint64_t residues=0,total=0;
  size_t chunklimit=10000000;bool small=false;int active=0;
  size_t sequence_limit=max((size_t)20000,min((size_t)40000,(size_t)160000000/q.size()));
  struct stat input_stat{};double input_bytes=stat(argv[2],&input_stat)==0?(double)input_stat.st_size:0;
  auto elapsed=[&](){return chrono::duration<double>(Clock::now()-start).count();};
  auto seconds_budget=[&](double targets){
   if(const char*v=getenv("PROTEIN_SEARCH_SECONDS"))return max(10.0,atof(v));
   return targets>12000000?82800.0:6900.0;
  };
  int configured_patterns=3;if(const char*v=getenv("PROTEIN_SEARCH_SHAPES"))configured_patterns=max(1,min(SHAPES,atoi(v)));
  int next_patterns=configured_patterns,next_threshold=0;
  for(int pass=0;pass<2;pass++){
   if(pass&&!active)break;
   if(getenv("PROTEIN_SEARCH_SINGLE_PASS")&&pass)break;
   Fasta reader(argv[2],false);Seq s;bool eof=false;vector<SeedIndex> indices;uint64_t done=0;
   auto pass_start=Clock::now();int patterns=pass?next_patterns:configured_patterns,filter_threshold=pass?next_threshold:0;
   uint64_t scanned_bytes=0,scanned_targets=0,last_bytes=0;double last_seconds=0;
   if(pass&&small){
    exhaustive(profiles,db,results,true);
    int rounds=3;if(const char*v=getenv("PROTEIN_SEARCH_ROUNDS"))rounds=max(1,min(3,atoi(v)));
    if(rounds>=3){
     vector<uint32_t> sampleids(sample.size());iota(sampleids.begin(),sampleids.end(),0);
     sort(sampleids.begin(),sampleids.end(),[&](auto a,auto b){return sample[a].aa.size()<sample[b].aa.size();});
     int refined=0;
     #pragma omp parallel for schedule(dynamic,1) reduction(+:refined)
     for(size_t qi=0;qi<profiles.size();qi++){
      auto &p=profiles[qi];if(!p.enriched)continue;
      auto &r=results[qi];
      for(auto &h:r.hits)if(h.id!=p.seq->id&&h.bits>=38)r.train(db[h.number],h.bits);
      if(enrich(p,r,residues,0.00001)){calibrate(p,sample,sampleids);refined++;}
      vector<TrainingHit>().swap(r.training);
     }
     cerr<<"refined "<<refined<<" profiles for a final exhaustive pass\n";
     if(refined)exhaustive(profiles,db,results,true);
    }
    break;
   }
   while(!eof){
    if(pass&&seconds_budget(total)-elapsed()<max(120.0,1.5*last_seconds+30)){
     cerr<<"runtime reserve: ending optional profile refinement after "<<done<<" targets\n";
     break;
    }
    auto chunk_start=Clock::now();uint64_t byte_start=reader.position();
    db.clear();size_t nres=0;
    while(nres<chunklimit&&db.size()<sequence_limit){if(!reader.next(s)){eof=true;break;}nres+=s.aa.size();db.push_back(move(s));}
    eof=eof||reader.ended();
    if(db.empty())break;
    #pragma omp parallel for schedule(dynamic,128)
    for(size_t i=0;i<db.size();i++)db[i].prepare();
    if(!pass){if(!total)first_target=db.front();residues+=nres;total+=db.size();}
    done+=db.size();cerr<<"pass "<<pass+1<<" database chunk: "<<db.size()<<" proteins, "<<nres<<" residues\n";
    bool brute=eof&&done==db.size()&&nres<=6000000;
    if(getenv("PROTEIN_SEARCH_SEEDED"))brute=false;
    if(!pass){
     small=brute;
     if(sample.empty()){
      size_t step=max((size_t)1,db.size()/1600);
      for(size_t i=0;i<db.size()&&sample.size()<1024;i+=step)if(db[i].aa.size()>=30&&db[i].aa.size()<=800)sample.push_back(db[i]);
     }
    }
    if(brute)exhaustive(profiles,db,results,pass);
    else{
     if(scanned_targets>=50000&&input_bytes>0&&last_bytes>0){
      double fraction=min(1.0,(double)scanned_bytes/input_bytes);
      double estimated_targets=scanned_targets/max(1e-9,fraction);
      double budget=seconds_budget(estimated_targets);
      double predicted=elapsed()+max(0.0,input_bytes-scanned_bytes)*last_seconds/last_bytes;
      if(predicted>budget*(pass?.92:.88)){
       if(patterns>1){patterns--;filter_threshold=max(filter_threshold,(pass?32:30)+2*(configured_patterns-patterns));
        cerr<<"runtime reserve: using "<<patterns<<" seed shapes and ungapped threshold "<<filter_threshold<<"\n";
       }else if(filter_threshold<38){filter_threshold=38;cerr<<"runtime reserve: raising ungapped threshold to 38\n";}
      }
     }
     if(indices.empty()){
      for(int p=0;p<patterns;p++)indices.emplace_back(profiles,p,pass);
      cerr<<"query seed indices ready\n";
     }
     seeded(profiles,db,indices,results,pass,patterns,filter_threshold);
    }
    scanned_bytes=reader.position();scanned_targets=done;last_bytes=scanned_bytes-byte_start;
    last_seconds=chrono::duration<double>(Clock::now()-chunk_start).count();
   }
   if(pass==0&&!getenv("PROTEIN_SEARCH_SINGLE_PASS")){
    double first_seconds=chrono::duration<double>(Clock::now()-pass_start).count();
    double remaining=seconds_budget(total)-elapsed();
    if(!small&&remaining<max(120.0,first_seconds*.42)){
     cerr<<"runtime reserve: sequence pass completed; omitting the optional profile pass\n";
     for(auto&r:results)vector<TrainingHit>().swap(r.training);
     break;
    }
    if(!small&&remaining<1.3*first_seconds){next_patterns=max(1,patterns-1);next_threshold=34;}
    vector<uint32_t> sampleids(sample.size());iota(sampleids.begin(),sampleids.end(),0);
    sort(sampleids.begin(),sampleids.end(),[&](auto a,auto b){return sample[a].aa.size()<sample[b].aa.size();});
    #pragma omp parallel for schedule(dynamic,1) reduction(+:active)
    for(size_t i=0;i<q.size();i++){
     if(enrich(profiles[i],results[i],residues)){calibrate(profiles[i],sample,sampleids);results[i].index();active++;}
     vector<TrainingHit>().swap(results[i].training);
    }
    cerr<<"built and calibrated "<<active<<" profiles\n";
   }
  }
  if(!total)throw runtime_error("no database sequences");
  bool any=false;for(auto&r:results)any=any||!r.hits.empty();
  if(!any){
   int raw=sw_scalar(profiles.front(),first_target);
   double bits=raw>0?max(0.0,bit_score(raw,profiles.front(),first_target)):0.0;
   results.front().add({first_target.id,(float)bits,raw,(uint32_t)first_target.aa.size(),first_target.number});
  }
  write_results(argv[3],q,results,residues);
  cerr<<"searched "<<q.size()<<" queries against "<<total<<" targets in "<<chrono::duration<double>(Clock::now()-start).count()<<" seconds\n";
 }catch(const exception&e){cerr<<"error: "<<e.what()<<'\n';return 1;}
 return 0;
}
