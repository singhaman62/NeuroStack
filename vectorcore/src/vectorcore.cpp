#include "vectorcore.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
namespace vc {
static void valid(const Vec& a) {
    if(a.empty()) throw std::invalid_argument("empty vector");
    for(float x:a) if(!std::isfinite(x)) throw std::invalid_argument("non-finite vector");
}
Vec normalize(Vec v,size_t dim) {
    if(v.size()!=dim) throw std::invalid_argument("dimension mismatch");
    valid(v); double norm=0; for(float x:v) norm+=double(x)*x;
    if(norm==0) throw std::invalid_argument("zero norm");
    norm=std::sqrt(norm); for(float& x:v) x=float(x/norm); return v;
}
double dot(const Vec& a,const Vec& b) {
    if(a.size()!=b.size()) throw std::invalid_argument("dimension mismatch");
    double s=0; for(size_t i=0;i<a.size();++i) s+=double(a[i])*b[i]; return s;
}
double cosine(const Vec& a,const Vec& b) {
    if(a.size()!=b.size()) throw std::invalid_argument("dimension mismatch");
    return std::clamp(dot(normalize(a,a.size()),normalize(b,b.size())),-1.0,1.0);
}
double euclidean(const Vec& a,const Vec& b) {
    if(a.size()!=b.size()) throw std::invalid_argument("dimension mismatch");
    valid(a);valid(b);double sum=0;for(size_t i=0;i<a.size();++i){double d=double(a[i])-b[i];sum+=d*d;}return std::sqrt(sum);
}
Index::Index(size_t dim,size_t m,size_t efc,uint32_t seed,bool diversity):dim_(dim),m_(m),efc_(efc),diversity_(diversity),rng_(seed){
    if(!dim||m<2||efc<m)throw std::invalid_argument("invalid index config");
}
int Index::level(){int l=0;std::uniform_int_distribution<size_t> d(1,m_);while(l<32&&d(rng_)==1)++l;return l;}
double Index::dist(const Vec& v,size_t i)const{return 1-std::clamp(dot(v,nodes_[i].v),-1.0,1.0);}
size_t Index::greedy(const Vec& v,size_t ep,int l)const{
    double best=dist(v,ep);bool changed=true;
    while(changed){changed=false;for(auto j:nodes_[ep].links[l]){double d=dist(v,j);if(d<best){best=d;ep=j;changed=true;break;}}}return ep;
}
std::vector<Index::Candidate> Index::layer_search(const Vec& v,size_t ep,size_t ef,int l)const{
    std::priority_queue<Candidate,std::vector<Candidate>,std::greater<Candidate>> todo;
    std::priority_queue<Candidate> best;
    std::unordered_set<size_t> seen;
    Candidate start{dist(v,ep),ep};todo.push(start);best.push(start);seen.insert(ep);
    while(!todo.empty()){
        auto [d,i]=todo.top();todo.pop();if(best.size()>=ef&&d>best.top().first)break;
        for(auto j:nodes_[i].links[l]){
            if(!seen.insert(j).second)continue;
            Candidate c{dist(v,j),j};
            if(best.size()<ef||c<best.top()){todo.push(c);best.push(c);if(best.size()>ef)best.pop();}
        }
    }
    std::vector<Candidate> result;while(!best.empty()){result.push_back(best.top());best.pop();}
    std::reverse(result.begin(),result.end());return result;
}
std::vector<size_t> Index::select_neighbors(const std::vector<Candidate>& candidates,size_t limit) const {
    if(diversity_){
        return detail::diverse_neighbors(candidates,limit,[this](size_t a,size_t b){
            return dist(nodes_[a].v,b);
        });
    }
    std::vector<size_t> result;
    result.reserve(std::min(candidates.size(),limit));
    for(size_t j=0;j<std::min(candidates.size(),limit);++j)result.push_back(candidates[j].second);
    return result;
}
void Index::prune(size_t i,int l){
    auto& links=nodes_[i].links[l];const size_t limit=l==0?2*m_:m_;
    if(links.size()<=limit)return;
    // Cache distances once rather than recomputing dot products in sort.
    std::vector<Candidate> candidates;
    candidates.reserve(links.size());
    for(auto j:links)candidates.emplace_back(dist(nodes_[i].v,j),j);
    std::sort(candidates.begin(),candidates.end());
    links=select_neighbors(candidates,limit);
}
void Index::upsert(uint64_t id,Vec v){
    v=normalize(std::move(v),dim_);std::unique_lock lock(mutex_);
    // Updated versions remain traversable in the graph but do not appear in results.
    auto old=live_.find(id);const size_t old_i=old==live_.end()?size_t(-1):old->second;
    const int l=level();const size_t idx=nodes_.size();
    nodes_.push_back({id,std::move(v),true,std::vector<std::vector<size_t>>(l+1)});
    if(max_level_<0){entry_=idx;max_level_=l;}
    else{
        size_t ep=entry_;const Vec& q=nodes_[idx].v;
        for(int layer=max_level_;layer>l;--layer)ep=greedy(q,ep,layer);
        for(int layer=std::min(l,max_level_);layer>=0;--layer){
            auto cs=layer_search(q,ep,efc_,layer);
            if(!cs.empty())ep=cs.front().second;
            // Choose either nearest or diversity-aware neighbors, including
            // reverse link pruning. Both modes share every other index setting.
            for(size_t other:select_neighbors(cs,m_)){nodes_[idx].links[layer].push_back(other);nodes_[other].links[layer].push_back(idx);prune(other,layer);}
        }
        if(l>max_level_){max_level_=l;entry_=idx;}
    }
    if(old_i!=size_t(-1))nodes_[old_i].live=false;live_[id]=idx;
}
bool Index::erase(uint64_t id){std::unique_lock lock(mutex_);auto it=live_.find(id);if(it==live_.end())return false;nodes_[it->second].live=false;live_.erase(it);return true;}
size_t Index::size()const{std::shared_lock lock(mutex_);return live_.size();}
std::vector<Hit> Index::search(Vec q,size_t k,bool approx,size_t ef)const{
    q=normalize(std::move(q),dim_);if(!k)throw std::invalid_argument("k must be positive");
    std::shared_lock lock(mutex_);k=std::min(k,live_.size());if(!k)return {};
    auto better=[](const Hit& a,const Hit& b){return a.score>b.score||(a.score==b.score&&a.id<b.id);};
    std::priority_queue<Hit,std::vector<Hit>,decltype(better)> heap(better);
    auto offer=[&](size_t i){if(!nodes_[i].live)return;Hit h{nodes_[i].id,1-dist(q,i)};if(heap.size()<k)heap.push(h);else if(better(h,heap.top())){heap.pop();heap.push(h);}};
    if(approx){size_t ep=entry_;for(int l=max_level_;l>0;--l)ep=greedy(q,ep,l);
        auto cs=layer_search(q,ep,std::min(nodes_.size(),std::max(k,ef)),0);
        for(auto [d,i]:cs)offer(i);
        // Tombstones or disconnected graph can leave too few live results; ensure k results.
        if(heap.size()<k){while(!heap.empty())heap.pop();for(auto [id,i]:live_)offer(i);}
    }else for(auto [id,i]:live_)offer(i);
    std::vector<Hit> hits;while(!heap.empty()){hits.push_back(heap.top());heap.pop();}std::sort(hits.begin(),hits.end(),better);return hits;
}
}
