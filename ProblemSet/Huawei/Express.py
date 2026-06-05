import sys
import math


def euclidean(point1, point2):
    return math.hypot(point1[0] - point2[0], point1[1] - point2[1])
    # return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def kmeans(points, K, max_iters=100):
    # Init: 取前K个点作为初始中心，如果货物数量少于社区数量K，则不去无货物的社区
    n = len(points)
    if n == 0:
        return [(0.0, 0.0)] * K

    centers = points[: min(K, n)]
    if len(centers) < K:
        centers.extend([(0.0, 0.0)] * (K - len(centers)))  # 补齐中心点到K个
    labels = [0] * n  # 每个点的标签

    for _ in range(max_iters):
        # Assignment step: 给每个点分配最近的中心
        changed = False
        for i, p in enumerate(points):
            min_dist = float("inf")
            best_cluster = -1
            for j, c in enumerate(centers):
                dist = euclidean(p, c)
                if dist < min_dist:
                    min_dist = dist
                    best_cluster = j
            if labels[i] != best_cluster:
                labels[i] = best_cluster
                changed = True

        # Update step: 重新计算每个中心
        new_centers = []
        for j in range(K):
            cluster_points = [points[i] for i in range(n) if labels[i] == j]
            if cluster_points:
                avg_x = sum(p[0] for p in cluster_points) / len(cluster_points)
                avg_y = sum(p[1] for p in cluster_points) / len(cluster_points)
                new_centers.append((avg_x, avg_y))
            else:
                new_centers.append(centers[j])  # 如果没有点分配到这个中心，保持不变
        centers = new_centers

        if not changed:
            break

    return centers


def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    K = int(next(it))  # 社区个数
    N = int(next(it))  # 快递包裹总数
    speed = int(next(it))  # 快递员速度

    points = []
    for _ in range(N):
        x = float(next(it))
        y = float(next(it))
        points.append((x, y))

    centers = kmeans(points, K)

    # 计算中心到原点的距离并排序
    origin = (0.0, 0.0)
    centers_with_dist = [(euclidean(center, origin), center) for center in centers]
    centers_with_dist.sort(key=lambda x: x[0])  # 按距离排序
    sorted_centers = [center for _, center in centers_with_dist]

    # 计算路径总长度
    total_distance = 0.0
    current_location = origin
    for center in sorted_centers:
        total_distance += euclidean(current_location, center)
        current_location = center
    # 最后回到原点
    total_distance += euclidean(current_location, origin)

    # 计算总时间
    total_time = total_distance / speed
    time_in_seconds = int(total_time * 3600)  # 转换为秒
    print(int(time_in_seconds))


if __name__ == "__main__":
    main()
