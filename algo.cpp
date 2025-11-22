#include <sstream>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <limits>
#include <queue>
#include <vector>
#include <random>
#include <chrono>
#include <mutex>
#include <utility>
#include <thread>
#include <atomic>
#include <iostream> 

#include "m4.h"
#include "m3.h"
#include "m2.h"
#include "m1.h"
#include "ezgl/application.hpp"
#include "ezgl/graphics.hpp"
#include "OSMDatabaseAPI.h"
#include "public.h"



#define INVALID_SEGMENT -1

struct Route {
    std::vector<IntersectionIdx> visited;        
    std::vector<StreetSegmentIdx> path;          
    std::unordered_set<int> deliveries_picked;   
    std::unordered_set<int> deliveries_done;     
    double cost = 0.0;

    void clear() {
        visited.clear();
        path.clear();
        deliveries_done.clear();
        deliveries_picked.clear();
        cost = 0.0;
    }
};

struct PathResult {
    double travel_time;
    std::vector<StreetSegmentIdx> path;
};

using PathCache = std::unordered_map<
    IntersectionIdx, 
    std::unordered_map<IntersectionIdx, PathResult>
>;

static const unsigned int MAX_CORES = 16;

// For Ant Colony Optimization
std::unordered_map<IntersectionIdx, std::unordered_map<IntersectionIdx, double>> pheromone_map;

std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());


void initialize_pheromone_uniform(const PathCache& path_cache, double initial_value);

Route ACO_main_loop(
    const std::vector<DeliveryInf>& deliveries,
    const std::vector<IntersectionIdx>& depots,
    const PathCache& path_cache,
    int max_iterations,
    int num_ants,
    float evaporation_rate,
    float pheromone_deposit_weight,
    const std::chrono::high_resolution_clock::time_point& start_time
);


Route construct_solution(
    const std::vector<DeliveryInf>& deliveries,
    const std::vector<IntersectionIdx>& depots,
    const PathCache& path_cache,
    double alpha,
    double beta,
    std::mt19937& local_rng
);

std::vector<CourierSubPath> subPathConverter(const Route& route, const PathCache& path_cache);

void dijkstra_single_source(
    IntersectionIdx start,
    const std::unordered_set<IntersectionIdx>& target,
    float turn_penalty,
    std::unordered_map<IntersectionIdx, PathResult>& result_map
);

PathCache build_path_cache(const std::vector<IntersectionIdx>& points, float turn_penalty);

void process_all_deliveries_at_curr(
    IntersectionIdx curr,
    const std::vector<DeliveryInf>& deliveries,
    std::unordered_set<int>& picked_up,
    std::unordered_set<int>& delivered,
    std::unordered_set<int>& remaining,
    Route& route
);

void update_pheromone(const Route& route, double deposit_weight);

void evaporate_pheromone(double evaporation_rate);

bool is_legal_route(const std::vector<IntersectionIdx>& visited, const std::vector<DeliveryInf>& deliveries);

Route perturb(const Route& route, const std::vector<DeliveryInf>& deliveries, const PathCache& path_cache);

void three_opt(Route& route, const std::vector<DeliveryInf>& deliveries, const PathCache& path_cache, const std::chrono::high_resolution_clock::time_point& start_time, int num_threads);

std::pair<double, std::vector<StreetSegmentIdx>> compute_route_cost_and_path(std::vector<IntersectionIdx>& visited, const PathCache& path_cache);

Route simulated_annealing(const Route& initial, const std::vector<DeliveryInf>& deliveries, const PathCache& path_cache, const std::chrono::high_resolution_clock::time_point& start_time);

std::unordered_map<IntersectionIdx, std::vector<IntersectionIdx>> build_candidate_lists(
    const Route& route,
    const PathCache& path_cache,
    int candidate_size
);

std::vector<CourierSubPath> travelingCourier(const float turn_penalty,
                                             const std::vector<DeliveryInf>& deliveries,
                                             const std::vector<IntersectionIdx>& depots)
{
    if(deliveries.empty() || depots.empty()) {
        return {};
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    std::unordered_set<IntersectionIdx> all_points_set;
    for(const auto& d : deliveries) {
        all_points_set.insert(d.pickUp);
        all_points_set.insert(d.dropOff);
    }
    for(IntersectionIdx depot : depots) {
        all_points_set.insert(depot);
    }

    std::vector<IntersectionIdx> all_points_vector(all_points_set.begin(), all_points_set.end());

    // Construct a cache with all possible travel segments to avoid recalculation
    PathCache path_cache = build_path_cache(all_points_vector, turn_penalty);
    auto build_cache_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_cache_time - start_time).count();
    std::cout << "Build cache duration: " << duration << " ms\n";

    double initial_pheromone_value = 0.4;
    initialize_pheromone_uniform(path_cache, initial_pheromone_value);

    std::cout << "path_cache size: " << path_cache.size() << "\n";

    int map_size = static_cast<int>(path_cache.size());
    int max_iterations;
    int num_ants;
    // Choose ant amount for ACO based on total path segments
    if(map_size < 30) {
        max_iterations = 100;
        num_ants = 20;
    } else if(map_size < 50) {
        max_iterations = 300;
        num_ants = 30;
    } else if (map_size < 160){
        max_iterations = 500;
        num_ants = 192;
    }else if (map_size < 250){
        max_iterations = 250;
        num_ants = 256;
    }else{
        max_iterations = 200;
        num_ants = 192;
    }

    // Ant Colony Optimization
    float evaporation_rate = 0.2;
    double pheromone_deposit_weight = 8000;
    Route best_route = ACO_main_loop(deliveries, depots, path_cache,
                                     max_iterations, num_ants,
                                     evaporation_rate, pheromone_deposit_weight,
                                     start_time);
    auto aco_time = std::chrono::high_resolution_clock::now();
    auto aco_duration = std::chrono::duration_cast<std::chrono::milliseconds>(aco_time - build_cache_time).count();
    std::cout << "ACO duration: " << aco_duration << " ms\n";

    //Route polish using 3-opt for larger data set
    if (map_size > 60){
        best_route = simulated_annealing(best_route, deliveries, path_cache, start_time);
        //three_opt(best_route, deliveries, path_cache, start_time, 16);
        if(best_route.visited.size() < 2 || best_route.cost >= std::numeric_limits<double>::max()) {
            return {};
        }
        return subPathConverter(best_route, path_cache);
    }

    

    return subPathConverter(best_route, path_cache);
}

// Initialize pheromone values of map
void initialize_pheromone_uniform(const PathCache& path_cache, double initial_value) {
    pheromone_map.clear();

    for(const auto& [from, to_map] : path_cache) {
        for(const auto& [to, _] : to_map) {
            pheromone_map[from][to] = initial_value;
        }
    }
}

// Ant Colony Optimization implementation
Route ACO_main_loop(const std::vector<DeliveryInf>& deliveries,
                    const std::vector<IntersectionIdx>& depots,
                    const PathCache& path_cache,
                    int max_iterations,
                    int num_ants,
                    float evaporation_rate,
                    float pheromone_deposit_weight,
                    const std::chrono::high_resolution_clock::time_point& start_time)
{
    Route global_best_route;
    global_best_route.cost = std::numeric_limits<double>::max();

    double alpha = 1.0; // Initial value for alpha
    double beta = 6.0;  // Initial value for beta

    // Multithreading for performance optimization
    int num_threads = std::min(num_ants, (int)MAX_CORES);
    if(num_threads <= 0) {
        num_threads = 1;
    }

    for(int iter = 0; iter < max_iterations; iter++) {
        
        //double progress = static_cast<double>(iter) / max_iterations;
        //alpha = 1.0 + std::pow(progress, 2.0) * 4.0;  // Increase alpha exponentially
        //beta = 5.0 - std::pow(progress, 2.0) * 4.0;   // Decrease beta exponentially

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_sec = std::chrono::duration<double>(now - start_time).count();
        if(elapsed_sec > 49.5) {
            std::cout<<"Time is up. Breaking at iteration "<< iter <<"\n";
            break;
        }

        std::vector<std::thread> threads;
        threads.reserve(num_threads);

        std::vector<std::vector<Route>> thread_routes(num_threads);

        int base_count = num_ants / num_threads;
        int remainder = num_ants % num_threads;

        int start_index = 0;
        // Exploration loop with multithreading
        for(int t = 0; t < num_threads; t++){
            int ant_count = base_count + (t < remainder ? 1 : 0);
            int begin = start_index;
            int end   = start_index + ant_count;
            start_index = end;

            threads.emplace_back(
                [&, t, begin, end]()
                {
                    std::mt19937 local_rng(std::chrono::steady_clock::now().time_since_epoch().count() + t*131542391UL);

                    for(int ant_i = begin; ant_i < end; ant_i++){
                        Route r = construct_solution(deliveries, depots, path_cache, alpha, beta, local_rng);

                        thread_routes[t].push_back(std::move(r));
                    }
                }
            );
        }
        for(auto &th : threads){
            th.join();
        }

        Route iteration_best;
        iteration_best.cost = std::numeric_limits<double>::max();

        // Group all legal routes in iteration
        std::vector<Route> all_valid_routes;
        for (int t = 0; t < num_threads; t++) {
            for (const auto& route : thread_routes[t]) {
                if (route.cost < std::numeric_limits<double>::max()) {
                    all_valid_routes.push_back(route);
                }
            }
        }

        if (all_valid_routes.empty()) continue;

        // Sort valid routes by cost, checking up to lowest ten costs
        int k = std::min((int)all_valid_routes.size(), 10); 
        std::partial_sort(all_valid_routes.begin(), all_valid_routes.begin() + k, all_valid_routes.end(),
            [](const Route& a, const Route& b) { return a.cost < b.cost; });

        // Reinforce best 10 routes of the iteration via pheromones
        for (int i = 0; i < k; ++i) {
            update_pheromone(all_valid_routes[i], pheromone_deposit_weight);
            if (all_valid_routes[i].cost < iteration_best.cost) {
                iteration_best = all_valid_routes[i];
            }
        }

        // Update best overall route
        if(iteration_best.cost < global_best_route.cost) {
            global_best_route = iteration_best;
            std::cout<<"Find global best "<<global_best_route.cost<<" at iteration: "<< iter<<"\n";
        }

        evaporate_pheromone(evaporation_rate);
    }
    std::cout<<"The ACO is over.\n";

    return global_best_route;
}

// Find route for ACO
Route construct_solution(const std::vector<DeliveryInf>& deliveries,
                         const std::vector<IntersectionIdx>& depots,
                         const PathCache& path_cache,
                         double alpha,
                         double beta,
                         std::mt19937& local_rng)
{
    Route route;
    route.clear();

    // Check for valid depots and path cache
    if(depots.empty() || path_cache.empty()){
        route.cost = std::numeric_limits<double>::max();
        return route;
    }
    std::uniform_int_distribution<int> depot_dist(0, (int)depots.size()-1);
    IntersectionIdx current = depots[depot_dist(local_rng)];
    route.visited.push_back(current);

    std::unordered_set<int> picked_up;
    std::unordered_set<int> delivered;
    std::unordered_set<int> remaining; 
    // Initialize remaining deliveries to all deliveries
    remaining.reserve(deliveries.size());
    for(int i = 0; i < (int)deliveries.size(); i++){
        remaining.insert(i);
    }

    // Process all deliveries at the current location
    // Also updates the picked_up and delivered sets while removing the deliveries from remaining
    process_all_deliveries_at_curr(current, deliveries, picked_up, delivered, remaining, route);

    while(!remaining.empty()) {
        std::vector<IntersectionIdx> candidates;
        candidates.reserve(remaining.size()*2);

        // Find all candidate intersections for the next move
        for(int i : remaining) {
            if(picked_up.count(i) == 0) {
                candidates.push_back(deliveries[i].pickUp);
            } 
            else if(delivered.count(i) == 0) {
                candidates.push_back(deliveries[i].dropOff);
            }
        }

        // Sort and remove duplicates from candidates
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        if(candidates.empty()) {
            route.cost = std::numeric_limits<double>::max();
            return route;
        }

        double sum_weight = 0.0;
        std::vector<double> weights(candidates.size(), 0.0);

        // Calculate weights for each candidate based on pheromone and distance
        for(size_t i = 0; i < candidates.size(); i++){
            auto it_map = path_cache.find(current);
            if(it_map == path_cache.end()) {
                weights[i] = 0.0;
                continue;
            }
            auto it_pathres = it_map->second.find(candidates[i]);
            if(it_pathres == it_map->second.end()) {
                weights[i] = 0.0;
                continue;
            }
            double dist_time = it_pathres->second.travel_time;
            if(dist_time <= 0.0) {
                weights[i] = 0.0;
                continue;
            }

            double pher = 1.0;
            auto it_pher = pheromone_map[current].find(candidates[i]);
            if(it_pher != pheromone_map[current].end()) {
                pher = it_pher->second;
            }

            double w = std::pow(pher, alpha) * std::pow(1.0/dist_time, beta);
            weights[i] = w;
            sum_weight += w;
        }

        if(sum_weight <= 0.0){
            route.cost = std::numeric_limits<double>::max();
            return route;
        }

        std::uniform_real_distribution<double> prob_dist(0.0, sum_weight);
        double r = prob_dist(local_rng);
        IntersectionIdx next_intersection = candidates.back(); // Fallback if no intersection is found

        // Find the next intersection based on the random number and weights
        double accum = 0.0;
        for(size_t i = 0; i < candidates.size(); i++){
            accum += weights[i];
            if(r <= accum) {
                next_intersection = candidates[i];
                break;
            }
        }

        auto& pathres = path_cache.at(current).at(next_intersection);
        route.path.insert(route.path.end(), pathres.path.begin(), pathres.path.end());
        route.cost += pathres.travel_time;
        route.visited.push_back(next_intersection);

        // Update the current location
        process_all_deliveries_at_curr(next_intersection, deliveries, picked_up, delivered, remaining, route);

        current = next_intersection;
    }

    double best_depot_time = std::numeric_limits<double>::max();
    IntersectionIdx best_depot = depots[0];

    // Find the best depot to return to
    for(auto dpt : depots){
        if(path_cache.count(current) && path_cache.at(current).count(dpt)){
            double t = path_cache.at(current).at(dpt).travel_time;
            if(t < best_depot_time){
                best_depot_time = t;
                best_depot = dpt;
            }
        }
    }
    if(best_depot_time == std::numeric_limits<double>::max()){
        route.cost = std::numeric_limits<double>::max();
        return route;
    } else {
        // Add the path to the depot to the route
        auto& pathres = path_cache.at(current).at(best_depot);
        route.path.insert(route.path.end(), pathres.path.begin(), pathres.path.end());
        route.cost += pathres.travel_time;
        route.visited.push_back(best_depot);
    }

    if(!is_legal_route(route.visited, deliveries)){
        route.cost = std::numeric_limits<double>::max();
    }else{
        //two_opt(route, path_cache, deliveries);
    }

    return route;
}

// Update pheromone values based on the route taken
// and the deposit weight
void update_pheromone(const Route& route, double deposit_weight) {
    if (route.visited.size() < 2 || route.cost <= 0.0 || route.cost >= std::numeric_limits<double>::max())
        return;

    double delta_pheromone = deposit_weight / route.cost;

    for (size_t i = 0; i < route.visited.size() - 1; ++i) {
        IntersectionIdx from = route.visited[i];
        IntersectionIdx to   = route.visited[i + 1];

        pheromone_map[from][to] += delta_pheromone;
    }
}

// Evaporate pheromone values over time
void evaporate_pheromone(double evaporation_rate) {
    for(auto & [from, to_map] : pheromone_map) {
        for(auto & [to, val] : to_map) {
            val *= (1.0 - evaporation_rate);
            if(val < 0.0) {
                val = 0.0;
            }
        }
    }
}

// Check if the route is legal by ensuring all deliveries are picked up and dropped off
// in the correct order
bool is_legal_route(const std::vector<IntersectionIdx>& visited,
    const std::vector<DeliveryInf>& deliveries)
{
    // First sort all deliveries to pickup and dropoff
    std::unordered_map<IntersectionIdx, std::vector<int>> pickup_at;
    std::unordered_map<IntersectionIdx, std::vector<int>> dropoff_at;
    pickup_at.reserve(deliveries.size());
    dropoff_at.reserve(deliveries.size());

    for (int i = 0; i < (int)deliveries.size(); i++){
        pickup_at[deliveries[i].pickUp].push_back(i);
        dropoff_at[deliveries[i].dropOff].push_back(i);
    }

    std::unordered_set<int> picked_up;
    picked_up.reserve(deliveries.size());
    std::unordered_set<int> dropped_off;
    dropped_off.reserve(deliveries.size());

    for (IntersectionIdx inter : visited) {
        // Anything in pickup should be put here
        if (pickup_at.count(inter)) {
            for (int d : pickup_at[inter]) {
                picked_up.insert(d);
            }
        }
        // If we picked up, drop off here
        if (dropoff_at.count(inter)) {
            for (int d : dropoff_at[inter]) {
                if (picked_up.count(d)) {
                    dropped_off.insert(d);
                }
                // If not pickup, ignore instead of return false to deal with multi case
            }
        }
    }

    // If some package is never dropped, return false
    return (dropped_off.size() == deliveries.size());
}

// Compute the cost and path of the route
std::pair<double, std::vector<StreetSegmentIdx>> compute_route_cost_and_path(std::vector<IntersectionIdx>& visited, const PathCache& path_cache){
    double total_cost = 0.0;
    std::vector<StreetSegmentIdx> total_path;

    if(visited.size() < 2) {
        return {0.0, {}};
    }

    // Check if the path_cache contains the required segments
    for(size_t i = 0; i < visited.size() - 1; i++){
        IntersectionIdx from = visited[i];
        IntersectionIdx to   = visited[i+1];

        if(!path_cache.count(from) || !path_cache.at(from).count(to)){
            return {std::numeric_limits<double>::max(), {}};
        }
        const auto& result = path_cache.at(from).at(to);
        total_cost += result.travel_time;
        total_path.insert(total_path.end(), result.path.begin(), result.path.end());
    }
    return {total_cost, total_path};
}


// Convert the route into subpaths for the courier
std::vector<CourierSubPath> subPathConverter(const Route& route, const PathCache& path_cache){
    std::vector<CourierSubPath> result;
    const std::vector<IntersectionIdx>& visited = route.visited;
    if(visited.size() < 2) return result;

    // Check if the path_cache contains the required segments
    for(size_t i = 0; i < visited.size() - 1; i++){
        IntersectionIdx start = visited[i];
        IntersectionIdx end   = visited[i+1];
        if(!path_cache.count(start) || !path_cache.at(start).count(end)) {
            continue;
        }
        const auto& pathres = path_cache.at(start).at(end);

        // Create a subpath object and fill it with the path information
        // and the start and end intersections
        CourierSubPath subpath;
        subpath.intersections = {start, end};
        subpath.subpath = pathres.path;

        result.push_back(std::move(subpath));
    }
    return result;
}


// Process all deliveries at the current intersection
// Updates the picked_up and delivered sets while removing the deliveries from remaining
void process_all_deliveries_at_curr(IntersectionIdx curr,
                                    const std::vector<DeliveryInf>& deliveries,
                                    std::unordered_set<int>& picked_up,
                                    std::unordered_set<int>& delivered,
                                    std::unordered_set<int>& remaining,
                                    Route& route)
{

    for (int i = 0; i < (int)deliveries.size(); ++i) {

        if(picked_up.count(i) == 0 && deliveries[i].pickUp == curr) {
            picked_up.insert(i);
            route.deliveries_picked.insert(i);
        }

        if(picked_up.count(i) && delivered.count(i) == 0 && deliveries[i].dropOff == curr) {
            delivered.insert(i);
            route.deliveries_done.insert(i);
            remaining.erase(i);
        }
    }
}

// Build the path cache for all intersections using Dijkstra's algorithm
PathCache build_path_cache(const std::vector<IntersectionIdx>& points, float turn_penalty) {
    PathCache full_cache;
    std::unordered_set<IntersectionIdx> target_set(points.begin(), points.end());
    int n = (int)points.size();

    // Multithreading for performance optimization
    int num_threads = std::min((int)MAX_CORES, n);
    if(num_threads <= 0) {
        num_threads = 1;
    }
    int batch_size = (n + num_threads - 1) / num_threads;

    std::mutex cache_mutex;
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    // Create a thread for each batch of intersections
    for (int t = 0; t < num_threads; t++){
        int begin = t * batch_size;
        int end   = std::min(begin + batch_size, n);

        threads.emplace_back([&, begin, end](){
            // Each thread will run Dijkstra's algorithm for its batch of intersections
            // and store the results in the full_cache
            for(int i = begin; i < end; i++){
                IntersectionIdx src = points[i];
                std::unordered_map<IntersectionIdx, PathResult> local_result;
                dijkstra_single_source(src, target_set, turn_penalty, local_result);

                {
                    std::lock_guard<std::mutex> guard(cache_mutex);
                    full_cache[src] = std::move(local_result);
                }
            }
        });
    }
    for(auto &th : threads){
        th.join();
    }

    return full_cache;
}


// Dijkstra's algorithm to find the shortest path from a single source intersection
// to all target intersections
void dijkstra_single_source(IntersectionIdx start,
                            const std::unordered_set<IntersectionIdx>& target,
                            float turn_penalty,
                            std::unordered_map<IntersectionIdx, PathResult>& result_map)
{
    result_map[start] = {0.0, {}};
    std::vector<double> g_cost(getNumIntersections(), std::numeric_limits<double>::infinity());
    g_cost[start] = 0.0;

    std::vector<StreetSegmentIdx> came_from(getNumIntersections(), -1);

    using Node = std::pair<double, IntersectionIdx>; 
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    pq.push({0.0, start});

    int found_count = (target.count(start) ? 1 : 0);
    int target_size = (int)target.size();

    // Dijkstra's algorithm loop
    while(!pq.empty()) {
        auto [curr_time, curr_inter] = pq.top();
        pq.pop();

        if(curr_time > g_cost[curr_inter]){
            continue;
        }


        if(target.count(curr_inter) && curr_inter != start) {

            // If the current intersection is a target, store the result
            std::vector<StreetSegmentIdx> path;
            IntersectionIdx trace = curr_inter;
            while(came_from[trace] != -1) {
                StreetSegmentIdx seg = came_from[trace];
                path.push_back(seg);
                StreetSegmentInfo seg_info = getStreetSegmentInfo(seg);
                trace = (seg_info.to == trace ? seg_info.from : seg_info.to);
            }
            std::reverse(path.begin(), path.end());

            result_map[curr_inter] = {curr_time, std::move(path)};

            if(++found_count == target_size) {
                return;
            }
        }


        int seg_count = getNumIntersectionStreetSegment(curr_inter);
        // Iterate through all street segments connected to the current intersection
        for(int i = 0; i < seg_count; i++){
            StreetSegmentIdx seg_id = getIntersectionStreetSegment(curr_inter, i);
            if(seg_id < 0 || seg_id >= getNumStreetSegments()) {
                continue;
            }
            StreetSegmentInfo info = getStreetSegmentInfo(seg_id);
            IntersectionIdx nxt = (info.from == curr_inter ? info.to : info.from);

            if(info.oneWay && info.to == curr_inter) {
                continue;
            }

            // Calculate the cost to next intersection
            double cost = findStreetSegmentTravelTime(seg_id);
            StreetSegmentIdx prev_seg = came_from[curr_inter];
            if(prev_seg != -1){
                StreetSegmentInfo prev_info = getStreetSegmentInfo(prev_seg);
                if(prev_info.streetID != info.streetID) {
                    // Add turn penalty if the street ID is different
                    cost += turn_penalty;
                }
            }

            // Update cost and path
            double new_cost = curr_time + cost;
            if(new_cost < g_cost[nxt]){
                g_cost[nxt] = new_cost;
                came_from[nxt] = seg_id;
                pq.push({new_cost, nxt});
            }
        }
    }
}

// Perturb the route using various methods
Route perturb(const Route& route,
    const std::vector<DeliveryInf>& deliveries,
    const PathCache& path_cache)
{
    int n = route.visited.size();

    //IntersectionIdx startDepot = route.visited.front();
    //IntersectionIdx endDepot = route.visited.back();

    Route new_route = route;
    bool changed = false;
    int attempts = 0;
    const int MAX_ATTEMPTS = 50;

    // 0 -> or-opt single intersection
    // 1 -> or-opt double intersection
    // 2 -> 2-opt
    // 3 -> 3-opt
    // 4 -> partial LNS
    const int MOVE_TYPES = 5;

    while(!changed && attempts < MAX_ATTEMPTS) {
        attempts++;

        int type = rng() % MOVE_TYPES;
        // Copy visited
        std::vector<IntersectionIdx> new_visited = route.visited;
        // These types are or-opt
        if(type == 0 && n > 3) {
            int i = rng() % (n-2) + 1;
            int j = rng() % (n-2) + 1;
            if(i == j) continue;

            IntersectionIdx moved = new_visited[i];
            new_visited.erase(new_visited.begin()+i);
            int insertPos = std::min(j, (int)new_visited.size());
            new_visited.insert(new_visited.begin()+insertPos, moved);

        } else if(type == 1 && n > 4) {
            int i = rng() % (n-3) + 1; 
            int j = rng() % (n-3) + 1;
            if(j == i || j == i+1) continue;
            if(j < i) std::swap(i, j);

            std::vector<IntersectionIdx> segment;
            segment.push_back(new_visited[i]);
            segment.push_back(new_visited[i+1]);

            // Erase
            new_visited.erase(new_visited.begin()+i, new_visited.begin()+i+2);

            //int insertPos = rng() % std::max(1, (int)new_visited.size());
            int insertPos = rng() % (new_visited.size() - 1) + 1;


            insertPos = std::min(insertPos, (int)new_visited.size());
            new_visited.insert(new_visited.begin()+insertPos, segment.begin(), segment.end());

        } else if(type == 2 && n > 4) {
            //2-opt
            int i = rng()%(n-3)+1;
            int j = rng()%(n-3)+1;
            if(i>=j) std::swap(i, j);
            std::reverse(new_visited.begin()+i, new_visited.begin()+j+1);

        } else if(type == 3 && n > 5) {
            //3-opt
            int i = rng() % (n-4) + 1;
            int j = i + 1 + rng() % (n - i - 3);
            int k = j + 1 + rng() % (n - j - 2);
            if(k >= n-1) continue; 

            std::reverse(new_visited.begin()+i+1, new_visited.begin()+j+1);
            std::reverse(new_visited.begin()+j+1, new_visited.begin()+k+1);

        } else if(type == 4 && n > 6) {
            //partial-LNS
            int removeCount = (rng()%2) + 2; // 2 or 3
            if(removeCount >= n-2) continue; 
            std::unordered_set<int> removedIdx;
            while((int)removedIdx.size() < removeCount) {
                int idx = rng()%(n-2)+1;
                removedIdx.insert(idx);
            }
            std::vector<IntersectionIdx> segment;
            std::vector<int> sortedIdx(removedIdx.begin(), removedIdx.end());
            std::sort(sortedIdx.begin(), sortedIdx.end(), std::greater<int>()); 
            for(int idx : sortedIdx) {
                segment.push_back(new_visited[idx]);
                new_visited.erase(new_visited.begin()+idx);
            }

            // Random insert them back
            for(auto &node : segment) {
                //int pos = rng()%(std::max(1, (int)new_visited.size()));
                int pos = rng() % (new_visited.size() - 1) + 1;

                new_visited.insert(new_visited.begin()+pos, node);
            }
        } else {
            continue;
        }
        //new_visited.front() = startDepot;
        //new_visited.back() = endDepot;

        if(is_legal_route(new_visited, deliveries)) {
            auto [new_cost, new_path] = compute_route_cost_and_path(new_visited, path_cache);
            Route candidate = route;
            candidate.visited = std::move(new_visited);
            candidate.path    = std::move(new_path);
            candidate.cost    = new_cost;

            return candidate; 
        }
    }
    // If change failed in 50 times
    return route;
}

// Simulated Annealing for route optimization
Route simulated_annealing(const Route& initial,
    const std::vector<DeliveryInf>& deliveries,
    const PathCache& path_cache,
    const std::chrono::high_resolution_clock::time_point& start_time)
{
    Route current = initial;
    Route best = current;

    const double T_min = 1e-2;
    const double speed = 0.99;
    const double initial_T = 5000.0;
    //const int max_no_improve_rounds = 3;

    double T = initial_T;
    int no_improve_rounds = 0;
    //double best_recent_cost = current.cost;
    const int threshold = 20;
    int reheat_count = 0; 
    const double reheat_multiplier = 1.2;
    //double increase_temp_rate = 1;

    while (true)
    {
        auto now = std::chrono::high_resolution_clock::now();
        double used_sec = std::chrono::duration<double>(now - start_time).count();
        // Break if time is up
        if (used_sec > 49.4) break;

        bool improved_this_round = false;

        // Simulated Annealing loop
        // With high temperature, accept worse solutions
        while (T > T_min)
        {
            Route candidate = perturb(current, deliveries, path_cache);
            //solve first intersection is not a depot:
            
            double delta = candidate.cost - current.cost;

            // Acceptance probability
            // If delta is negative, accept the new solution
            double rand_01 = (rng() % 1000) / 1000.0; 
            //double accept_prob = std::exp(-delta / T);
            double accept_prob = (delta < 0) ? 1.0 : std::exp(-delta/(T * 0.1));

            if ((delta < -1e-5)||((delta <= 1e-5) &&(rand_01 < accept_prob))) {
                current = candidate;
                if (current.cost < best.cost - 1e-5) {
                    best = current;
                    improved_this_round = true;
                    std::cout << "[SA] Improved: " << best.cost << "\n";
                }
            }

            T *= speed;

            if (std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - start_time).count() > 49.0) {
                return best;
            }
        }

        if (!improved_this_round) {
            no_improve_rounds++;
            if(no_improve_rounds >= threshold) {
                reheat_count++;
                T = initial_T * std::pow(reheat_multiplier, reheat_count);
                no_improve_rounds = 0;
            }
        } else {
            std::cout<<"Improved by SA, round: "<<no_improve_rounds<<"\n";
            reheat_count = 0;
            no_improve_rounds = 0;
            T = std::max(T_min, best.cost * 0.05);
        }

        /*if (no_improve_rounds >= max_no_improve_rounds) {
            std::cout << "[SA] No improvement in " << max_no_improve_rounds << " rounds. Reheating.\n";
            no_improve_rounds = 0;
            increase_temp_rate *= 1.2;
            T = initial_T*increase_temp_rate;
            T = initial_T;
            if (T>50000) T = 50000;
        }*/

        // Always reheat temperature
       // T = initial_T;
    }

    return best;
}

// 3-opt optimization for route improvement
// This function attempts to find a better route by reversing segments of the route
void three_opt(Route& route, const std::vector<DeliveryInf>& deliveries, const PathCache& path_cache, const std::chrono::high_resolution_clock::time_point& start_time, int num_threads){
    int n = route.visited.size();
    if (n < 6) return;

    std::atomic<bool> improved_any = true;
    std::atomic<bool> time_up = false;

    //Build candidate lists
    int candidate_size = 5;
    std::unordered_map<IntersectionIdx, std::vector<IntersectionIdx>> candidate_lists = build_candidate_lists(route, path_cache, candidate_size);
   
    while (improved_any && !time_up) {
        improved_any = false;
        double best_cost = route.cost;
        std::vector<IntersectionIdx> best_visited = route.visited;
        std::vector<StreetSegmentIdx> best_path;
        std::mutex result_mutex;
        std::vector<std::thread> threads;

        
        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                for (int i = 1 + t; i < n - 4; i += num_threads) {
                    for (int j = i + 1; j < n - 3; ++j) {
                        for (int k = j + 1; k < n - 2; ++k) {
                            if ((j - i) < 4 && (k - j) < 4) continue;
                            auto now = std::chrono::high_resolution_clock::now();
                            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() > 49000){
                                time_up = true;
                                return;
                            }
                            //Check if this move is promising
                            auto& candidates = candidate_lists[route.visited[i]];
                            bool is_promising = (std::find(candidates.begin(), candidates.end(), route.visited[j]) != candidates.end()) ||
                                                (std::find(candidates.begin(), candidates.end(), route.visited[k]) != candidates.end());
                            if(!is_promising) continue;
                            
                            std::vector<IntersectionIdx> original = route.visited;
                            std::vector<std::vector<IntersectionIdx>> variants;

                            // Same 7 variants as before
                            std::vector<IntersectionIdx> v1 = original;
                            std::reverse(v1.begin() + i, v1.begin() + j + 1);
                            variants.push_back(v1);

                            std::vector<IntersectionIdx> v2 = original;
                            std::reverse(v2.begin() + j + 1, v2.begin() + k + 1);
                            variants.push_back(v2);

                            std::vector<IntersectionIdx> v3 = v1;
                            std::reverse(v3.begin() + j + 1, v3.begin() + k + 1);
                            variants.push_back(v3);

                            std::vector<IntersectionIdx> v4 = original;
                            std::reverse(v4.begin() + i, v4.begin() + k + 1);
                            variants.push_back(v4);

                            std::vector<IntersectionIdx> seg1(original.begin() + i, original.begin() + j + 1);
                            std::vector<IntersectionIdx> seg2(original.begin() + j + 1, original.begin() + k + 1);
                            std::vector<IntersectionIdx> v5 = original;
                            v5.erase(v5.begin() + i, v5.begin() + k + 1);
                            v5.insert(v5.begin() + i, seg2.begin(), seg2.end());
                            v5.insert(v5.begin() + i + seg2.size(), seg1.begin(), seg1.end());
                            variants.push_back(v5);

                            std::vector<IntersectionIdx> seg11 = seg1;
                            std::reverse(seg11.begin(), seg11.end());
                            std::vector<IntersectionIdx> v6 = original;
                            v6.erase(v6.begin() + i, v6.begin() + k + 1);
                            v6.insert(v6.begin() + i, seg2.begin(), seg2.end());
                            v6.insert(v6.begin() + i + seg2.size(), seg11.begin(), seg11.end());
                            variants.push_back(v6);

                            std::vector<IntersectionIdx> seg22 = seg2;
                            std::reverse(seg22.begin(), seg22.end());
                            std::vector<IntersectionIdx> v7 = original;
                            v7.erase(v7.begin() + i, v7.begin() + k + 1);
                            v7.insert(v7.begin() + i, seg22.begin(), seg22.end());
                            v7.insert(v7.begin() + i + seg22.size(), seg1.begin(), seg1.end());
                            variants.push_back(v7);

                            for (auto& candidate : variants) {
                                if (!is_legal_route(candidate, deliveries)) continue;
                                auto [new_cost, new_path] = compute_route_cost_and_path(candidate, path_cache);
                                if (new_cost + 1e-6 < best_cost) {
                                    std::lock_guard<std::mutex> lock(result_mutex);
                                    if (new_cost + 1e-6 < best_cost) {
                                        best_cost = new_cost;
                                        best_visited = std::move(candidate);
                                        best_path = std::move(new_path);
                                        improved_any = true;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        for (auto& th : threads) th.join();

        if (improved_any) {
            route.visited = std::move(best_visited);
            route.path = std::move(best_path);
            route.cost = best_cost;
            auto now = std::chrono::high_resolution_clock::now();

            std::cout<<"Improved by 3-opt: "<<route.cost<<std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count()<<"\n";
          
        }  
    }
    //Extra SA if time left//
    /*auto now = std::chrono::high_resolution_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() < 44000) {
        Route sa_route = simulated_annealing(route, deliveries, path_cache, start_time);
        if (sa_route.cost < route.cost) {
            std::cout << "SA improved the route from " << route.cost << " to " << sa_route.cost << "\n";
            route = sa_route;
        }
    }*/
}

// Helper function for 3-opt to build candidate lists
std::unordered_map<IntersectionIdx, std::vector<IntersectionIdx>> build_candidate_lists(
    const Route& route,
    const PathCache& path_cache,
    int candidate_size) 
{
    std::unordered_map<IntersectionIdx, std::vector<IntersectionIdx>> candidate_lists;
    for(auto node : route.visited) {
        std::vector<std::pair<double, IntersectionIdx>> neighbors;
        if(path_cache.find(node) != path_cache.end()) {
            for(const auto& pair : path_cache.at(node)) {
                IntersectionIdx neighborIdx = pair.first;
                PathResult pr = pair.second;
                neighbors.push_back({pr.travel_time, neighborIdx});
            }
            std::sort(neighbors.begin(), neighbors.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<IntersectionIdx> candidates;
            for (int i = 0; i < std::min(candidate_size, (int)neighbors.size()); i++){
                candidates.push_back(neighbors[i].second);
            }
            candidate_lists[node] = std::move(candidates);
        }
    }
    return candidate_lists;
}