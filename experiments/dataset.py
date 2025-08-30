import csv

from experiments.srsd import (
    dataset_easy,
    dataset_hard,
    dataset_medium,
    hints_easy,
    hints_hard,
    hints_medium,
)
from experiments.utils import load_json, sample_dataset


def feynman_equations(dataset_path, skip_equations: set = None):
    dataset = []
    with open(dataset_path) as file_obj:
        heading = next(file_obj)
        reader_obj = csv.reader(file_obj)
        for row in reader_obj:
            if row[1] == "":
                break

            id = int(row[1])
            if id in skip_equations:
                continue

            output = row[2]
            formula = row[3]
            num_vars = (row.index("") - 5) // 3

            bounds = {output: None}
            for i in range(num_vars):
                var_name = row[5 + (3 * i)]
                var_bounds = (int(row[6 + (3 * i)]), int(row[7 + (3 * i)]))
                var_sample = "uniform"
                bounds[var_name] = (var_sample, var_bounds)

            dataset.append((id, (output + " = " + formula, bounds)))

    dataset.sort()
    return dataset


def feynman_dataset(
    dataset_path,
    equations_to_keep,
    num_samples,
    noise,
    use_hints=False,
    hints_path=None,
):
    equations = feynman_equations(
        dataset_path, skip_equations=set(range(1, 101)) - equations_to_keep
    )
    all_hints = load_json(hints_path) if use_hints else None
    add_extra_vars = False
    dataset = sample_dataset(equations, num_samples, noise, add_extra_vars)
    return dataset, all_hints


def synthetic_equations(equations_to_keep):
    dataset = []
    eqs = [
        "(((log(0.7380730015204348) * -0.3534590601860507) * cos(y3)) - -0.014779695247204272) / 0.0743091588566407",
        "((((sin(0.5338804102233872) - sin(y3)) / (exp(0.4075816174839227) * 0.6469106561344935)) / (-0.22707320909720427 / exp(-0.7931307698428721 * y3))) - 2.8895368580708696) / 29.826578785836713",
        "((exp(y1 * 0.2959918919811054) + sin(1.4176813865751245 + (-0.3603299288332837 - 0.9821251378108521))) - 1.4617797101254453) / 1.1460867220165323",
        "((y1 / (exp(-0.038022565266282775) + (log(0.6174814920495882) - -1.908243228137733))) - -0.029225566361142284) / 1.2129700180731984",
        "(((-0.29864890128882254 - (((-1.2410429612445026 - -0.28390016588556827) - ((-0.5970026869756996 - (0.2877572719183961 + exp(-0.5923456374967294))) + y2)) / y4)) + exp(-1.587422185538864)) - -6.0477108822646946) / 51.821606325944416",
        #"((exp(((y4 * y2) / (0.43061441926367566 / -0.8375777064717856)) / (1.3248428368607035 - y3)) / (exp(y5 / y5) + (cos(y5) - y2))) - -6.2647251591291995e38) / 6.264725123624843e39",
        "(cos(0.733338207345186 / (((y3 - y3) + -0.5125495989798776) - y1)) - 0.7583980050419368) / 0.4771216809233067",
        "(((0.9641456367708526 / exp(-0.9507009019093721)) * ((cos(y5) * -0.8213713927774805) + y5)) - 1.1744006142588952) / 7.071094970697009",
        "((0.14660294442218194 + (sin(-0.43905330486989885 / y1) + cos(((y3 + (y3 - y4)) - (0.7767996303611469 + 0.555441079741897)) / -0.14288532855951225))) - 0.16756986298285015) / 0.8122525306796762",
        "(((-1.1088402764236214 + -1.2288853125480579) / (exp(y2) + y3)) - 0.40873735511015363) / 8.199685097544714",
        #"((exp(0.578169791886182) * (exp((y1 + y3) * (y1 / (1.7369352486746672 + (y3 / 0.09434172633551335)))) / cos(y4))) - -1.93664281200828e6) / 1.918087438346092e7",
        "(((((y1 * 1.5869813343655552) - (-1.3256792256791476 * -1.1984858222889072)) / ((-0.07446557040338737 / ((y2 / -1.049745007299047) + -1.060053288215608)) / -0.40260123202298737)) * (exp(y5) - cos(y3))) - 2.8533637055082015) / 1595.9768242573386",
        "(((-0.09627815013811394 - -1.0954139542381394) * (cos(0.34329364757373126 - y2) / (y5 * y2))) - -0.16109955666115672) / 3.792612430004176",
        "((log(0.06284925391179372) / ((cos(y1 / (((-0.83711681861373 * y4) / y1) + -0.4264481117806424)) + y3) * cos(y5))) - -4.44481123632974) / 367.97813876359487",
        "(((cos(y1) * exp(0.19980208307011282 - y4)) + 0.7353262563600674) - -1.8154902705926779) / 23.432776604834945",
        "((cos(y3) + log(0.42379066241969787)) - -0.9961933768152023) / 0.6922141955385968",
        "((((y2 * -0.07964704093678603) * ((y2 * -3.0575114943356168) * cos(y5))) * exp(0.28125404631262474 + 1.356271196401497)) - -2.121470585484521) / 9.589426176326485",
        "(((((y3 / y4) + y1) + ((y3 - 2.1070096784976458) / ((-1.43551667740227 / cos(y1)) / exp(0.17180098220732806)))) + exp(y5)) - 22.199541515280018) / 110.16844577519718",
        "(((sin(y4) - (1.2633884039294785 / ((1.9164023358544584 / -0.05870281873431343) / cos(-0.9075663483721748)))) - (log(0.670176597530927) - y2)) - 0.6838212762758896) / 2.833007562570726",
        "((((y2 / y5) / (cos(y5) / ((y1 - -1.9894052722418494) / sin(0.10538692950295739)))) - sin(2.4581106246862694 + (0.6132040793458141 / y1))) - 211.21087544925788) / 1680.3692576161015",
    ]

    for idx, eq in enumerate(eqs):
        if idx not in equations_to_keep:
            continue
        bounds = {"y" + str(i): ("uniform", (-5, 5)) for i in range(1, 6)}
        dataset.append((idx, ("y = " + eq, bounds)))

    dataset.sort()  # sort ids
    return dataset


def synthetic_dataset(num_samples, noise, **kwargs):
    equations = synthetic_equations(kwargs.get("equations_to_keep", set(range(0, 20))))
    try:
        all_hints = load_json(kwargs.get('hints_path')) if kwargs.get('use_hints') else None
        if kwargs.get('use_hints') and all_hints:
            print(f"Loaded {len(all_hints)} hints from {kwargs.get('hints_path')}")
    except Exception as e:
        print(f"Error loading hints: {e}")
        all_hints = None
    add_extra_vars = True
    dataset = sample_dataset(equations, num_samples, noise, add_extra_vars)
    return dataset, all_hints


def srsd_equations():
    datasets = {
        "Easy SRSD": (dataset_easy, hints_easy),
        "Medium SRSD": (dataset_medium, hints_medium),
        "Hard SRSD": (dataset_hard, hints_hard),
    }
    dataset_order = ["Hard SRSD", "Medium SRSD", "Easy SRSD"]
    return datasets, dataset_order


def srsd_dataset(equations_order, num_samples, noise, use_hints=False, hints_path=None):
    equations_dict, _ = srsd_equations()
    equations = equations_dict[equations_order][0]
    all_hints = equations_dict[equations_order][1] if use_hints else None

    equations = [(idx, eq_bounds) for idx, eq_bounds in enumerate(equations)]

    dataset = sample_dataset(equations, num_samples, noise, add_extra_vars=True)
    return dataset, all_hints