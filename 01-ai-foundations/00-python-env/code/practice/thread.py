# 线程
import threading
import time

# 定义一个 I/O 密集型任务（比如下载网页）
def io_bound_task(url):
    print(f"线程 {threading.current_thread().name} 开始下载: {url}")
    # time.sleep 模拟网络延迟（属于 I/O 阻塞）
    time.sleep(2) 
    print(f"线程 {threading.current_thread().name} 下载完成: {url}")

# if __name__ == "__main__":
urls = ["URL_A", "URL_B", "URL_C"]
start_time = time.time()

threads = []
# 创建并启动 3 个线程
for url in urls:
    t = threading.Thread(target=io_bound_task, args=(url,))
    threads.append(t)
    t.start()

# 等待所有线程执行完毕
for t in threads:
    t.join()

# 因为是并发执行，总耗时大约只有 2 秒，而不是 6 秒
print(f"多线程总耗时: {time.time() - start_time:.2f} 秒")

# 进程
import multiprocessing

def process_task(url):
    print(f"进程 {multiprocessing.current_process().name} 开始下载: {url}")
    time.sleep(2)
    print(f"进程 {multiprocessing.current_process().name} 下载完成: {url}")

if __name__ == "__main__":
    urls = ["URL_A", "URL_B", "URL_C"]
    start_time = time.time()

    processes = []
    for url in urls:
        p = multiprocessing.Process(target=process_task, args=(url,))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    print(f"多进程总耗时: {time.time() - start_time:.2f} 秒")
    
# 协程
import asyncio

async def coroutine_task(url):
    print(f"协程 {asyncio.current_task().get_name()} 开始下载: {url}")
    await asyncio.sleep(2)
    print(f"协程 {asyncio.current_task().get_name()} 下载完成: {url}")

if __name__ == "__main__":
    urls = ["URL_A", "URL_B", "URL_C"]
    start_time = time.time()

    async def main():
        tasks = [coroutine_task(url) for url in urls]
        await asyncio.gather(*tasks)

    asyncio.run(main())

    print(f"协程总耗时: {time.time() - start_time:.2f} 秒")
    
# 进程池
from multiprocessing import Pool

if __name__ == "__main__":
    urls = ["URL_A", "URL_B", "URL_C"]
    start_time = time.time()

    with Pool() as pool:
        pool.map(process_task, urls)

    print(f"进程池总耗时: {time.time() - start_time:.2f} 秒")