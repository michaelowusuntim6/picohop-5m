#define _GNU_SOURCE
#include "thread_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <utility>

#include <sched.h>
#include <unistd.h>

namespace picohop {

namespace {

int read_int_file(const std::string& path, int fallback) {
    std::ifstream in(path);
    int v = fallback;
    if (in) {
        in >> v;
        if (!in) return fallback;
    }
    return v;
}

bool sys_cpu_dir(const std::string& name, int* cpu) {
    // Accept exactly "cpu<digits>".
    if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0) return false;
    for (size_t i = 3; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
    }
    *cpu = std::atoi(name.c_str() + 3);
    return *cpu >= 0;
}

bool set_affinity(const std::vector<int>& cpus) {
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) {
        if (c < 0 || c >= CPU_SETSIZE) return false;
        CPU_SET(c, &set);
    }
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

}  // namespace

std::vector<std::vector<int>> ThreadPool::physical_cores() {
    std::vector<std::vector<int>> cores;
    DIR* d = ::opendir("/sys/devices/system/cpu");
    if (!d) return cores;
    std::vector<std::pair<std::pair<int, int>, int>> entries;  // (pkg,core),cpu
    while (dirent* e = ::readdir(d)) {
        int cpu = 0;
        if (!sys_cpu_dir(e->d_name, &cpu)) continue;
        const std::string base = std::string("/sys/devices/system/cpu/") + e->d_name;
        if (read_int_file(base + "/online", 1) == 0) continue;
        const int pkg = read_int_file(base + "/topology/physical_package_id", 0);
        const int core = read_int_file(base + "/topology/core_id", cpu);
        entries.push_back({{pkg, core}, cpu});
    }
    ::closedir(d);
    std::sort(entries.begin(), entries.end());
    // Group by (package, core) using a small linear scan (few CPUs).
    std::vector<std::pair<std::pair<int, int>, std::vector<int>>> groups;
    for (const auto& kv : entries) {
        bool placed = false;
        for (auto& g : groups) {
            if (g.first == kv.first) { g.second.push_back(kv.second); placed = true; break; }
        }
        if (!placed) groups.push_back({kv.first, {kv.second}});
    }
    for (auto& g : groups) {
        std::sort(g.second.begin(), g.second.end());
        cores.push_back(g.second);
    }
    return cores;
}

std::vector<AffinityCandidate> ThreadPool::affinity_candidates(int max_threads) {
    if (max_threads < 1) max_threads = 1;
    std::vector<AffinityCandidate> out;
    auto add = [&](const std::string& name, int threads, std::vector<int> cpus) {
        if (threads < 1 || threads > max_threads) return;
        if (!cpus.empty() && static_cast<int>(cpus.size()) < threads) return;
        for (const auto& c : out) {
            if (c.threads == threads && c.cpus == cpus) return;
        }
        out.push_back(AffinityCandidate{name, threads, std::move(cpus)});
    };

    // Unpinned reference: exactly the previous behaviour.
    add("unpinned", max_threads, {});

    const auto cores = physical_cores();
    std::vector<int> all;
    for (const auto& core : cores) {
        for (int cpu : core) all.push_back(cpu);
    }
    std::sort(all.begin(), all.end());

    if (cores.size() >= 2 && max_threads >= 2) {
        // One SMT sibling from each of the first two physical cores.
        add("phys-even", 2, {cores[0][0], cores[1][0]});
        if (cores[0].size() >= 2 && cores[1].size() >= 2) {
            add("phys-odd", 2, {cores[0][1], cores[1][1]});
        }
    }
    if (!cores.empty() && cores[0].size() >= 2 && max_threads >= 2) {
        // Both SMT siblings of the same physical core (expected slower).
        add("smt-same-core", 2, {cores[0][0], cores[0][1]});
    }
    if (!all.empty()) {
        const int n = std::min<int>(max_threads, static_cast<int>(all.size()));
        std::vector<int> cpus(all.begin(), all.begin() + n);
        add("all-cpus", n, std::move(cpus));
    }
    return out;
}

bool ThreadPool::pin_self(int cpu) {
    if (cpu < 0) return false;
    return set_affinity({cpu});
}

ThreadPool::ThreadPool(int threads, const std::vector<int> cpus) {
    if (threads < 1) threads = 1;
    if (!cpus.empty()) {
        // Pinned mode: one worker per CPU, calling thread waits.
        main_participates_ = false;
        worker_cpus_ = cpus;
    }
    pthread_mutex_init(&mu_, nullptr);
    pthread_cond_init(&cv_, nullptr);
    pthread_cond_init(&done_cv_, nullptr);
    workers_.resize(static_cast<size_t>(threads));
    start_args_.resize(static_cast<size_t>(threads));
    for (int i = 0; i < threads; ++i) {
        start_args_[static_cast<size_t>(i)] = StartArg{this, i};
        pthread_create(&workers_[static_cast<size_t>(i)], nullptr,
                       [](void* p) -> void* {
                           StartArg* arg = static_cast<StartArg*>(p);
                           arg->pool->pin_worker(arg->index);
                           arg->pool->worker_loop();
                           return nullptr;
                       }, &start_args_[static_cast<size_t>(i)]);
    }
}

void ThreadPool::pin_worker(int index) {
    if (worker_cpus_.empty()) return;
    const int cpu = worker_cpus_[static_cast<size_t>(index) % worker_cpus_.size()];
    pin_self(cpu);
}

ThreadPool::~ThreadPool() {
    pthread_mutex_lock(&mu_);
    stop_ = true;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mu_);
    for (pthread_t t : workers_) pthread_join(t, nullptr);
    pthread_cond_destroy(&done_cv_);
    pthread_cond_destroy(&cv_);
    pthread_mutex_destroy(&mu_);
}

void ThreadPool::worker_loop() {
    for (;;) {
        pthread_mutex_lock(&mu_);
        while (queue_.empty() && !stop_) pthread_cond_wait(&cv_, &mu_);
        if (stop_ && queue_.empty()) { pthread_mutex_unlock(&mu_); return; }
        const Job job = queue_.back();
        queue_.pop_back();
        pthread_mutex_unlock(&mu_);

        job.fn->operator()(job.begin, job.end);

        pthread_mutex_lock(&mu_);
        if (--pending_ == 0) pthread_cond_signal(&done_cv_);
        pthread_mutex_unlock(&mu_);
    }
}

void ThreadPool::parallel_for(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    const int nworkers = static_cast<int>(workers_.size());
    if (nworkers <= 1) { fn(0, total); return; }
    const int chunks = std::min(nworkers, total);
    if (chunks <= 1) { fn(0, total); return; }
    // When the caller participates it owns chunk 0; otherwise workers cover
    // every chunk. Either way the queued chunks are [first, chunks).
    const int first = main_participates_ ? 1 : 0;
    const int queued = chunks - first;
    pthread_mutex_lock(&mu_);
    pending_ = static_cast<size_t>(queued);
    queue_.clear();
    queue_.reserve(static_cast<size_t>(queued));
    for (int i = chunks - 1; i >= first; --i) {
        const int b = static_cast<int>(static_cast<int64_t>(i) * total / chunks);
        const int e = static_cast<int>(static_cast<int64_t>(i + 1) * total / chunks);
        queue_.push_back(Job{&fn, b, e});
    }
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mu_);

    if (main_participates_) {
        const int b0 = 0;
        const int e0 = static_cast<int>(static_cast<int64_t>(1) * total / chunks);
        fn(b0, e0);
    }

    pthread_mutex_lock(&mu_);
    while (pending_ != 0) pthread_cond_wait(&done_cv_, &mu_);
    pthread_mutex_unlock(&mu_);
}

}  // namespace picohop
