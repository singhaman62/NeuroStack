#include "vectorcore.hpp"
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <thread>
#include <atomic>
void check(bool ok){if(!ok)throw std::runtime_error("assertion failed");}
int main(){
    using namespace vc;
    check(std::abs(cosine({3,4},{6,8})-1)<1e-6);
    check(std::abs(euclidean({0,0},{3,4})-5)<1e-6);
    check(dot({1,2},{3,4})==11);
    try{normalize({0,0},2);throw std::runtime_error("zero accepted");}catch(const std::invalid_argument&){}
    // Candidates 1 and 2 are redundant; candidate 3 covers a different direction.
    std::vector<std::pair<double,size_t>> candidates{{.1,1},{.2,2},{.3,3}};
    auto between=[](size_t a,size_t b){return (a==2&&b==1)?.05:1.0;};
    auto chosen=detail::diverse_neighbors(candidates,2,between);
    check(chosen==std::vector<size_t>({1,3}));
    auto fill=detail::diverse_neighbors(candidates,3,between);
    check(fill==std::vector<size_t>({1,3,2}));
    auto strict=detail::diverse_neighbors(candidates,3,between,false);
    check(strict==std::vector<size_t>({1,3}));
    Index diverse(2,16,100,42,true);
    diverse.upsert(1,{1,0});diverse.upsert(2,{0,1});diverse.upsert(3,{-1,0});
    check(diverse.search({0,1},1,true)[0].id==2);
    diverse.upsert(2,{-1,0});check(diverse.erase(3));
    check(diverse.search({1,0},1,true)[0].id==1);
    Index x(2);x.upsert(3,{1,0});x.upsert(1,{1,0});x.upsert(2,{0,1});
    auto h=x.search({1,0},2,false);check(h.size()==2&&h[0].id==1&&h[1].id==3);
    auto a=x.search({1,0},3,true);check(a.size()==3&&a[0].id==1);
    x.upsert(1,{-1,0});check(x.size()==3&&x.search({1,0},1,false)[0].id==3);
    check(x.erase(3)&&!x.erase(3));check(x.search({1,0},1,true)[0].id==2);
    std::atomic<bool> good=true;std::thread reader([&]{for(int i=0;i<100;i++)if(x.search({1,0},1,false).empty())good=false;});
    for(int i=4;i<104;i++)x.upsert(i,{1,float(i)});reader.join();check(good&&x.size()==102);
    std::cout<<"VectorCore native tests passed\n";
}
