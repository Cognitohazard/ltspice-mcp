The Python API's `inspect` computes each query once. It read a long answer
page by page, computing the query again for every page, so a large
component list or results view took as many evaluations as it had pages.
