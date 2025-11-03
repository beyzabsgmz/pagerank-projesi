import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv)!= 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a page from all pages in the corpus at random.
    """
    prob_dist = {}
    num_pages = len(corpus)
    
    # Eğer sayfanın giden bağlantısı yoksa (sarkan düğüm)
    if not corpus[page]:
        # Her sayfaya eşit olasılıkla dağıt
        for p in corpus:
            prob_dist[p] = 1 / num_pages
        return prob_dist

    # Olasılıkları hesapla
    num_links = len(corpus[page])
    
    # Rastgele bir sayfaya atlama olasılığı
    random_prob = (1 - damping_factor) / num_pages
    
    # Bir bağlantıyı takip etme olasılığı
    link_prob = damping_factor / num_links
    
    for p in corpus:
        # Her sayfa için temel "atlama" olasılığını ata
        prob_dist[p] = random_prob
        # Eğer mevcut sayfadan bu sayfaya bir bağlantı varsa, ek olasılığı ekle
        if p in corpus[page]:
            prob_dist[p] += link_prob
            
    return prob_dist


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    page_ranks = {page: 0 for page in corpus}
    
    # İlk örneği rastgele seç
    current_sample = random.choice(list(corpus.keys()))
    page_ranks[current_sample] += 1
    
    # Kalan n-1 örneği oluştur
    for _ in range(n - 1):
        # Bir sonraki adıma geçiş için olasılık modelini al
        model = transition_model(corpus, current_sample, damping_factor)
        
        pages = list(model.keys())
        probabilities = list(model.values())
        
        # Olasılıklara göre bir sonraki örneği seç
        current_sample = random.choices(pages, weights=probabilities, k=1)
        
        # Ziyaret sayısını artır
        page_ranks[current_sample] += 1
        
    # Sayımları oranlara dönüştürmek için normalleştir
    for page in page_ranks:
        page_ranks[page] /= n
        
    return page_ranks


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    num_pages = len(corpus)
    
    # Başlangıçta her sayfaya eşit rank ata
    ranks = {page: 1 / num_pages for page in corpus}
    
    while True:
        new_ranks = {}
        max_change = 0
        
        for page in corpus:
            # Formülün ilk kısmı: (1 - d) / N
            new_rank_val = (1 - damping_factor) / num_pages
            
            # Formülün ikinci kısmı: d * Σ(PR(i) / NumLinks(i))
            summation = 0
            for i in corpus:
                # Eğer sayfa 'i' 'page'e bağlantı veriyorsa
                if page in corpus[i]:
                    summation += ranks[i] / len(corpus[i])
                # Sarkan düğüm durumu: 'i'nin giden bağlantısı yoksa
                if not corpus[i]:
                    summation += ranks[i] / num_pages
                    
            new_rank_val += damping_factor * summation
            new_ranks[page] = new_rank_val
            
        # Yakınsama kontrolü: en büyük rank değişikliğini bul
        for page in corpus:
            change = abs(ranks[page] - new_ranks[page])
            if change > max_change:
                max_change = change
                
        # Eğer değişiklik toleransın altındaysa döngüyü sonlandır
        if max_change < 0.001:
            break
            
        # Bir sonraki yineleme için rankları güncelle
        ranks = new_ranks
        
    return ranks


if __name__ == "__main__":
    main()