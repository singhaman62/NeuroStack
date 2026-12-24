#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <queue>
#include <unordered_map>
#include <random>
#include <shared_mutex>
#include <utility>

namespace vc {
using Vec = std::vector<float>;
struct Hit { uint64_t id; double score; };
Vec normalize(Vec v, size_t dim);
double dot(const Vec& a, const Vec& b);
double cosine(const Vec& a,const Vec& b);
double euclidean(const Vec& a,const Vec& b);
namespace detail {
// Candidates must be ascending by (query distance, internal node ID).
// Reject a redundant candidate when an already accepted neighbor is closer to
// it than the query is. Optionally fill unused capacity from rejected nodes.
template<class PairDistance>
std::vector<size_t> diverse_neighbors(
    const std::vector<std::pair<double,size_t>>& candidates, size_t limit,
    PairDistance pair_distance, bool keep_pruned=true) {
    std::vector<size_t> selected, rejected;
    selected.reserve(limit);
    for (auto [distance_to_query, id] : candidates) {
        if (selected.size() == limit) break;
        bool redundant=false;
        for (auto neighbor : selected) {
            if (pair_distance(id, neighbor) < distance_to_query) {
                redundant=true; break;
            }
        }
        if (redundant) rejected.push_back(id);
        else selected.push_back(id);
    }
    if (keep_pruned)
        for (auto id : rejected) {
            if (selected.size()==limit) break;
            selected.push_back(id);
        }
    return selected;
}
}
class Index {
    struct Node { uint64_t id; Vec v; bool live=true; std::vector<std::vector<size_t>> links; };
    using Candidate=std::pair<double,size_t>;
    size_t dim_, m_, efc_;
    bool diversity_;
    std::vector<Node> nodes_;
    std::unordered_map<uint64_t,size_t> live_;
    size_t entry_=0;
    int max_level_=-1;
    std::mt19937 rng_;
    mutable std::shared_mutex mutex_;
    int level();
    double dist(const Vec& v,size_t i) const;
    size_t greedy(const Vec& v,size_t ep,int layer) const;
    std::vector<Candidate> layer_search(const Vec& v,size_t ep,size_t ef,int layer) const;
    std::vector<size_t> select_neighbors(const std::vector<Candidate>& candidates,size_t limit) const;
    void prune(size_t i,int layer);
public:
    explicit Index(size_t dim,size_t m=16,size_t efc=100,uint32_t seed=42,bool diversity=false);
    void upsert(uint64_t id,Vec v);
    bool erase(uint64_t id);
    size_t size() const;
    std::vector<Hit> search(Vec q,size_t k,bool approximate,size_t ef=64) const;
};
}
